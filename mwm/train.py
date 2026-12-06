"""LoRA training of WAN2.2-TI2V-5B on CALVIN clips.

    accelerate launch --config_file configs/accelerate/single_node.yaml \
        -m mwm.train --config configs/calvin/train.yaml [--flag value ...]

CALVIN H5 clips are encoded on the fly by the VAE. Text contexts come from a T5 cache (`--text_cache`); the text encoder is never loaded. Only the LoRA
adapters train, with AdamW at a constant learning rate. Mixed precision (bf16) comes from the accelerate config.
Checkpoints are `<output_dir>/step-N.safetensors` (LoRA tensors only). `--max_steps` is the absolute global step
to stop at; the finite CALVIN dataset is simply iterated for as many epochs as that takes.

Resuming: `--resume .../step-N.safetensors` loads the LoRA weights and continues counting at step N. The AdamW
state starts fresh (it is not saved), and every run seeds from `--seed`, so a resumed run with the same seed
replays the original run's data order and noise from its first batches. Pass a different `--seed` when resuming.
"""

from __future__ import annotations

import argparse
import os
import re
from functools import partial

import torch
from safetensors.torch import save_file
from tqdm import tqdm

from mwm.config import as_list, parse_args
from mwm.data.vae_input import normalize_vae_input
from mwm.models.lora import TARGET_MODULES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LoRA training of WAN2.2-TI2V-5B on CALVIN.")
    a = p.add_argument
    a("--model_root", default="models", help="Directory that contains Wan-AI/Wan2.2-TI2V-5B/.")
    a("--data", default="calvin", choices=["calvin"])
    a("--text_cache", required=True, help="T5 context cache: packed .safetensors files (list / comma-separated).")
    a("--output_dir", required=True, help="Where step-N.safetensors checkpoints are written.")
    # CALVIN
    a("--train_h5", help="[calvin] Training H5 files (list / comma-separated).")
    a("--val_h5", help="[calvin] Validation H5 files; empty disables validation.")
    a("--height", type=int, default=256)
    a("--width", type=int, default=384)
    a("--num_frames", type=int, default=17)
    a("--stride", type=int, default=1, help="[calvin] Training window stride: a window starts every N frames of each episode.")
    a("--val_stride", type=int, default=8, help="[calvin] Validation window stride (as --stride).")
    a("--val_steps", type=int, default=2000, help="[calvin] Validate every this many steps.")
    a("--val_max_batches", type=int, default=None, help="[calvin] Validate on the first N batches only (smoke runs).")
    a("--vae_batch_size", type=int, default=16, help="[calvin] Clips per VAE forward pass.")
    a("--legacy_calvin_normalization", action=argparse.BooleanOptionalAction, default=False,
      help="[calvin] Cast VAE inputs to bf16 before scaling, matching the original implementation.")
    # Optimization
    a("--batch_size", type=int, default=1, help="Per-GPU batch size.")
    a("--gradient_accumulation_steps", type=int, default=1)
    a("--learning_rate", type=float, default=1e-4)
    a("--weight_decay", type=float, default=0.01)
    a("--lora_rank", type=int, default=32)
    a("--lora_targets", default=",".join(TARGET_MODULES), help="DiT module names that get LoRA adapters.")
    a("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    a("--max_steps", type=int, required=True, help="Absolute global step to stop at (a resumed run starts at its N).")
    a("--save_steps", type=int, default=2000)
    a("--resume", help="LoRA checkpoint step-N.safetensors to continue from (fresh AdamW state).")
    a("--num_workers", type=int, default=8, help="DataLoader workers.")
    a("--seed", type=int, default=0, help="Base seed; each process adds its rank. The same seed replays data order "
                                          "and noise, so use a different seed when resuming.")
    return p


def resume_step(path: str | None) -> int:
    """Global step encoded in a `step-N.safetensors` name (0 for other names or no checkpoint)."""
    match = re.fullmatch(r"step-(\d+)\.safetensors", os.path.basename(path)) if path else None
    return int(match.group(1)) if match else 0


# ---------------------------------------------------------------- models and batches
def load_models(args, device):
    """`(pipe, vae_pipe)`: the DiT with LoRA adapters, and for CALVIN a VAE-only `WanTI2V` (both on `device`)."""
    from mwm.models.loading import load_vae
    from mwm.pipeline import WanTI2V

    pipe = WanTI2V.from_pretrained(args.model_root, vae=False, device=device)
    pipe.add_lora(args.lora_rank, as_list(args.lora_targets), checkpoint=args.resume)
    vae_pipe = WanTI2V(vae=load_vae(args.model_root, device), device=device)
    return pipe, vae_pipe


@torch.no_grad()
def encode_clips(vae_pipe, video: torch.Tensor, vae_batch_size: int, *,
                 legacy_calvin_normalization: bool = False) -> torch.Tensor:
    """Float clips `[B,T,H,W,3]` in [0,1] -> latents, encoded untiled `vae_batch_size` clips at a time."""
    latents = []
    for i in range(0, len(video), vae_batch_size):
        chunk = normalize_vae_input(video[i:i + vae_batch_size].to(vae_pipe.device), vae_pipe.dtype,
                                    legacy_calvin_normalization=legacy_calvin_normalization)
        latents.append(vae_pipe.encode_video(chunk.permute(0, 4, 1, 2, 3)))
    return torch.cat(latents)


def lookup_contexts(text_cache, keys: list[str]) -> torch.Tensor:
    return torch.stack([text_cache.get(k) for k in keys])


def calvin_inputs(batch: dict, vae_pipe, text_cache, vae_batch_size: int, *,
                  legacy_calvin_normalization: bool = False) -> dict:
    """CalvinWindows batch -> `training_loss` kwargs (latents, context by prompt, 2x3 per-cell losses)."""
    from mwm.data.calvin import CALVIN_GRID, CALVIN_VIEWS

    return {"latents": encode_clips(vae_pipe, batch["video"], vae_batch_size,
                                    legacy_calvin_normalization=legacy_calvin_normalization),
            "context": lookup_contexts(text_cache, batch["prompt"]), "cell_grid": CALVIN_GRID,
            "cell_names": list(CALVIN_VIEWS)}


def make_dataloaders(args, accelerator, vae_pipe):
    """`(train loader, validation loader or None, make_inputs)`, where `make_inputs(batch)` gives `training_loss` kwargs.

    Accelerate shards the loaders over processes. Clips stay on the CPU until `encode_clips`.
    """
    from mwm.data.calvin import CalvinWindows
    from mwm.data.text_cache import load_text_cache

    text_cache = load_text_cache(as_list(args.text_cache))
    loader_kwargs = dict(num_workers=args.num_workers, prefetch_factor=1 if args.num_workers else None)
    def windows(paths, stride):
        dataset = CalvinWindows(as_list(paths), args.num_frames, stride, args.height, args.width)
        if len(dataset) == 0:
            raise ValueError(f"no CALVIN windows in {paths}")
        return dataset

    def prepare(dataset, shuffle):
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, **loader_kwargs)
        return accelerator.prepare_data_loader(loader, device_placement=False)

    train = prepare(windows(args.train_h5, args.stride), shuffle=True)
    val = None
    if as_list(args.val_h5):
        dataset = windows(args.val_h5, args.val_stride)
        if args.val_max_batches is not None:  # first windows only, so every validation pass runs to the end
            n = args.val_max_batches * args.batch_size * accelerator.num_processes
            dataset = torch.utils.data.Subset(dataset, range(min(n, len(dataset))))
        val = prepare(dataset, shuffle=False)
    return train, val, partial(calvin_inputs, vae_pipe=vae_pipe, text_cache=text_cache,
                               vae_batch_size=args.vae_batch_size,
                               legacy_calvin_normalization=args.legacy_calvin_normalization)

def forever(loader):
    """Iterate a (finite or infinite) loader epoch after epoch."""
    while True:
        yield from loader


# ---------------------------------------------------------------- training
@torch.no_grad()
def validate(model, loader, make_inputs, accelerator) -> dict[str, float]:
    """Mean of every loss entry over the validation loader (each batch averaged over processes)."""
    totals: dict[str, float] = {}
    batches = 0
    for batch in loader:
        out = model(**make_inputs(batch), use_gradient_checkpointing=False)
        for key, value in out.items():
            totals[key] = totals.get(key, 0.0) + accelerator.gather(value.detach()).float().mean().item()
        batches += 1
    return {f"val_{key}": value / max(batches, 1) for key, value in totals.items()}


def save_lora(accelerator, model, output_dir: str, step: int) -> None:
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        state = {k: v.detach().cpu().contiguous() for k, v in accelerator.unwrap_model(model).lora_state_dict().items()}
        os.makedirs(output_dir, exist_ok=True)
        save_file(state, os.path.join(output_dir, f"step-{step}.safetensors"), metadata={"format": "pt"})


def train(args, pipe, vae_pipe, accelerator) -> int:
    """Run the training loop until `args.max_steps`; returns the final global step."""
    optimizer = torch.optim.AdamW([p for p in pipe.parameters() if p.requires_grad], lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    model, optimizer = accelerator.prepare(pipe, optimizer)
    loader, val_loader, make_inputs = make_dataloaders(args, accelerator, vae_pipe)

    step = start_step = resume_step(args.resume)
    if accelerator.is_main_process:
        print(f"training {args.data} from step {start_step} to {args.max_steps} on {accelerator.num_processes} process(es)")

    batches = forever(loader)
    progress = tqdm(total=args.max_steps, initial=step, disable=not accelerator.is_local_main_process)
    while step < args.max_steps:
        inputs = make_inputs(next(batches))  # fetch first: accumulate() reads the loader's end-of-epoch state
        with accelerator.accumulate(model):
            out = model(**inputs, use_gradient_checkpointing=args.gradient_checkpointing)
            accelerator.backward(out["loss"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if not accelerator.sync_gradients:
            continue
        step += 1
        logs = {key: value.item() for key, value in out.items()}  # this process's batch, like the old logger
        progress.update(1)
        progress.set_postfix(loss=f"{logs['loss']:.4f}")
        if step % args.save_steps == 0:
            save_lora(accelerator, model, args.output_dir, step)
        if val_loader is not None and step % args.val_steps == 0:
            logs.update(validate(model, val_loader, make_inputs, accelerator))
            if accelerator.is_main_process:
                progress.write(f"step {step}: val_loss {logs['val_loss']:.6f}")
    progress.close()
    if step != start_step and step % args.save_steps != 0:
        save_lora(accelerator, model, args.output_dir, step)
    return step


def main(argv=None) -> None:
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, set_seed

    parser = build_parser()
    args = parse_args(parser, argv)
    if args.data != "calvin":
        parser.error("--data must be calvin")
    if not as_list(args.train_h5):
        parser.error("--train_h5 is required")
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps,
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)])
    set_seed(args.seed, device_specific=True)
    pipe, vae_pipe = load_models(args, accelerator.device)
    train(args, pipe, vae_pipe, accelerator)


if __name__ == "__main__":
    main()
