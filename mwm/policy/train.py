"""Train the CALVIN action policy: action head plus the video LoRA, jointly, through the action loss.

    accelerate launch -m mwm.policy.train --config configs/calvin/policy_train.yaml [--flag value ...]

The DiT LoRA starts from the CALVIN video checkpoint (`--lora`, step-64000) and keeps training at
`--lora_learning_rate`; the head trains at `--learning_rate`. Both follow a one-cycle schedule (cosine, warmup
`--warmup_steps`), gradients are clipped at 1, and an exponential moving average of head and LoRA is kept.
Observations are VAE-encoded on the fly. The effective batch is batch_size x processes x accumulation windows
(64 in the best recipe: 4 x 4 GPUs x 4).

Augmentation: every training window is drawn twice (`--aug_views 2`), each copy randomly shifted by up to
`--aug_shift` native pixels (read from the raw CALVIN split, `--native_dir`). Both copies go through one backbone
and head forward ([view 1; view 2], so a micro-batch of 8 windows is 16 forwards), both get the action loss, and
`--pair_consistency` weights the symmetric KL divergence between their predicted bin distributions.
Validation frames are never shifted.

Every `--val_every` steps (and at the end) the raw and the averaged weights are scored on fixed validation
windows (mean squared error of the executed action chunk, gripper as +-1) and the better of the two is written to
`<output_dir>/last.safetensors`; `best.safetensors` keeps the best score so far. Intermediate selected/raw/EMA weights are archived
with --keep_every.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from mwm.config import as_list, parse_args
from mwm.models.lora import TARGET_MODULES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the WAN CALVIN action policy.")
    a = p.add_argument
    a("--model_root", default="models", help="Directory that contains Wan-AI/Wan2.2-TI2V-5B/.")
    a("--lora", required=True, help="CALVIN video LoRA to start from (step-N.safetensors, rank --lora_rank).")
    a("--text_cache", required=True, help="CALVIN T5 context cache (.safetensors) with every training/validation prompt.")
    a("--train_h5", required=True, help="Language episodes, e.g. training_s128_h8_hsv_depth.h5.")
    a("--val_h5", required=True, help="Validation language episodes, e.g. validation_s128_h8_hsv_depth.h5.")
    a("--native_dir", default=None, help="Raw CALVIN split --train_h5 was built from (episode_XXXXXXX.npz); "
                                         "needed by --aug_shift.")
    a("--output_dir", required=True)
    a("--legacy_calvin_normalization", action=argparse.BooleanOptionalAction, default=False,
      help="Cast VAE inputs to bf16 before scaling, matching the original CALVIN implementation.")
    # Model
    a("--layer", type=int, default=29, help="DiT block whose output feeds the head.")
    a("--lora_rank", type=int, default=32)
    a("--lora_targets", default=",".join(TARGET_MODULES))
    a("--chunk", type=int, default=17, help="Actions predicted per plan.")
    a("--hidden", type=int, default=768)
    a("--depth", type=int, default=6)
    a("--heads", type=int, default=12)
    a("--lang_tokens", type=int, default=16)
    a("--state_fourier", type=int, default=0, help="Fourier bands on the robot state (0: raw state).")
    a("--feature_mlp", type=int, choices=[0, 1], default=0)
    a("--bins", type=int, default=256, help="Uniform action bins on [-1, 1] per dimension.")
    # Optimization
    a("--batch_size", type=int, default=8, help="Per-GPU windows per micro-batch (x aug_views forwards).")
    a("--gradient_accumulation_steps", type=int, default=2)
    a("--learning_rate", type=float, default=3e-4, help="Head learning rate (one-cycle peak).")
    a("--lora_learning_rate", type=float, default=1e-4, help="LoRA learning rate (one-cycle peak).")
    a("--weight_decay", type=float, default=0.05, help="Head weight decay (the LoRA has none).")
    a("--max_steps", type=int, default=20000)
    a("--keep_every", type=int, default=0, help="Archive selected, raw and EMA weights every N validation steps.")
    a("--expect_effective_batch", type=int, default=0, help="Fail if windows per optimizer step differ (0 disables).")
    a("--wan_noise", choices=["fixed", "random"], default="fixed", help="WAN future noise during training only.")
    a("--dry_run", action="store_true", help="Print resolved options without loading data or models.")
    a("--warmup_steps", type=int, default=150)
    a("--ema_decay", type=float, default=0.999)
    a("--stride", type=int, default=1, help="Training window stride.")
    a("--num_workers", type=int, default=4)
    a("--seed", type=int, default=777)
    # Augmentation
    a("--aug_shift", type=int, default=4, help="Random-shift pad in native static-camera pixels; 0 disables.")
    a("--aug_views", type=int, default=2, choices=[1, 2], help="Shifted copies of every training window.")
    a("--pair_consistency", type=float, default=1.0,
      help="Weight of the symmetric KL between the two views' predictions (needs --aug_views 2).")
    a("--log_every", type=int, default=50)
    # Validation
    a("--val_every", type=int, default=2000)
    a("--val_stride", type=int, default=8)
    a("--val_limit", type=int, default=1500, help="Evenly spaced validation windows kept from the population.")
    a("--val_windows", type=int, default=960, help="Evenly spaced windows of those that are scored.")
    a("--val_batch_size", type=int, default=16)
    return p


@torch.no_grad()
def encode_batch(backbone, batch) -> torch.Tensor:
    from mwm.policy.backbone import build_panel

    panels = torch.stack([build_panel(s, g) for s, g in zip(batch["rgb_static"], batch["rgb_gripper"])])
    return backbone.encode(panels)


@torch.no_grad()
def validate(backbone, head, dataset, batches, contexts, index, device, accelerator) -> float:
    """Mean squared error of the predicted chunk (gripper as the +-1 that is executed), summed over ranks."""
    from mwm.policy.data import collate

    head.eval()
    train_noise, backbone.noise_generator = backbone.noise_generator, None
    sq_err = torch.zeros((), device=device, dtype=torch.float64)
    count = torch.zeros((), device=device, dtype=torch.float64)
    try:
        for ids in batches:
            batch = collate([dataset[i] for i in ids])
            context = contexts[torch.tensor([index[p] for p in batch["prompt"]], device=device)]
            features = backbone(encode_batch(backbone, batch), context)
            predicted = head.predict(features, context, batch["state"].to(device)).float().clone()
            predicted[..., 6] = torch.where(predicted[..., 6] > 0, 1.0, -1.0)
            target = batch["action"].to(device).float()
            sq_err += (predicted - target).pow(2).sum().double()
            count += target.numel()
    finally:
        head.train()
        backbone.noise_generator = train_noise
    if accelerator.num_processes > 1:
        sq_err, count = accelerator.reduce(sq_err, "sum"), accelerator.reduce(count, "sum")
    if count == 0:
        raise ValueError("validation has no action elements to score")
    return float(sq_err / count)


def pair_views(batch: dict) -> dict:
    """[view 1; view 2] along the batch: the shifted copies stacked behind the originals, labels repeated."""
    out = {k: v for k, v in batch.items() if k not in ("rgb_static2", "rgb_gripper2")}
    for key in ("rgb_static", "rgb_gripper"):
        out[key] = torch.cat([batch[key], batch[key + "2"]])
    for key in ("action", "state"):
        out[key] = torch.cat([batch[key], batch[key]])
    out["prompt"] = list(batch["prompt"]) * 2
    return out


def main(argv=None) -> None:
    args = parse_args(build_parser(), argv)
    args.lora_targets = as_list(args.lora_targets)
    if args.keep_every and (args.keep_every < 0 or args.keep_every % args.val_every):
        raise SystemExit("--keep_every must be a positive multiple of --val_every.")
    if args.dry_run:
        print(json.dumps(vars(args), indent=2))
        return
    if args.aug_views == 2 and not args.aug_shift:
        raise SystemExit("--aug_views 2 draws two shifted copies; it needs --aug_shift.")
    if args.pair_consistency and args.aug_views != 2:
        raise SystemExit("--pair_consistency ties two views together; it needs --aug_views 2.")
    if args.aug_shift and not args.native_dir:
        raise SystemExit("--aug_shift shifts the native frames; pass --native_dir (the raw CALVIN training split).")

    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, set_seed

    from mwm.data.text_cache import load_text_cache
    from mwm.policy.backbone import WanFeatures
    from mwm.policy.checkpoint import HEAD_KEYS, save_policy
    from mwm.policy.data import PolicyWindows, collate
    from mwm.policy.head import ActionHead

    # bf16 autocast around the head's training forward; the backbone runs its own autocast.
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=args.gradient_accumulation_steps,
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)])
    set_seed(args.seed)
    effective_batch = args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    if args.expect_effective_batch and effective_batch != args.expect_effective_batch:
        raise SystemExit(f"effective batch {effective_batch} != expected {args.expect_effective_batch}; "
                         "adjust batch_size or gradient_accumulation_steps for the process count")
    device = accelerator.device
    os.makedirs(args.output_dir, exist_ok=True)
    if accelerator.is_main_process:
        with open(os.path.join(args.output_dir, "config.json"), "w") as f:
            json.dump({k: v for k, v in vars(args).items() if k != "config"}, f, indent=2)

    train_set = PolicyWindows(args.train_h5, args.chunk, args.stride, native_dir=args.native_dir,
                              shift=args.aug_shift, views=args.aug_views)
    if len(train_set) < args.batch_size:
        raise ValueError(f"training dataset has no full batches at batch_size={args.batch_size}")
    val_set = PolicyWindows(args.val_h5, args.chunk, args.val_stride, limit=args.val_limit)
    # Validation: a fixed window set cut into fixed batches, batch b on rank b % processes (any GPU count).
    n_val = min(args.val_windows, len(val_set))
    if n_val <= 0:
        raise ValueError("validation requires at least one window")
    picks = [round(i * (len(val_set) - 1) / max(n_val - 1, 1)) for i in range(n_val)]
    val_batches = [picks[k:k + args.val_batch_size] for k in range(0, n_val, args.val_batch_size)]
    val_batches = val_batches[accelerator.process_index::accelerator.num_processes]
    accelerator.print(f"windows: train {len(train_set)}, validation {n_val} of {len(val_set)}; effective batch "
                      f"{args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps} "
                      f"windows x {args.aug_views} views")

    cache = load_text_cache(args.text_cache)
    prompts = sorted({p for ds in (train_set, val_set) for p, _, _ in ds.episodes.values()})
    missing = [p for p in prompts if p not in cache]
    if missing:
        raise KeyError(f"{len(missing)} prompts missing from {args.text_cache}, e.g. {missing[:3]}")
    index = {p: i for i, p in enumerate(prompts)}
    contexts = torch.stack([cache.get(p) for p in prompts]).to(device)

    backbone = WanFeatures(args.model_root, args.lora, layer=args.layer, lora_rank=args.lora_rank,
                           lora_targets=args.lora_targets, device=device,
                           legacy_calvin_normalization=args.legacy_calvin_normalization)
    if args.wan_noise == "random":
        backbone.noise_generator = torch.Generator("cpu").manual_seed(
            args.seed * 1000 + 17 + accelerator.process_index)
    lora_params = backbone.lora_parameters()
    for p in lora_params:
        p.requires_grad_(True)
    head = ActionHead(**{k: getattr(args, k) for k in HEAD_KEYS}).to(device)
    accelerator.print(f"head {sum(p.numel() for p in head.parameters()) / 1e6:.1f}M parameters, "
                      f"LoRA {sum(p.numel() for p in lora_params) / 1e6:.1f}M")

    optimizer = torch.optim.AdamW([
        {"params": list(head.parameters()), "lr": args.learning_rate, "weight_decay": args.weight_decay},
        {"params": lora_params, "lr": args.lora_learning_rate, "weight_decay": 0.0},
    ])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.learning_rate, args.lora_learning_rate], total_steps=args.max_steps,
        pct_start=min(max(args.warmup_steps / args.max_steps, 1e-3), 0.5), anneal_strategy="cos")
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate,
        drop_last=True, pin_memory=True, persistent_workers=args.num_workers > 0)
    # Only the head is DDP-wrapped; LoRA gradients are averaged by hand below. The scheduler is stepped once per
    # optimizer step, so it is not prepared.
    head, optimizer, loader = accelerator.prepare(head, optimizer, loader)
    if len(loader) == 0:
        raise ValueError("prepared training loader has no batches")
    inner = getattr(head, "module", head)

    ema_head = {k: v.detach().clone().float() for k, v in inner.state_dict().items() if v.dtype.is_floating_point}
    ema_lora = {k: v.to(device) for k, v in backbone.lora_state_dict().items()}
    lora_named = {n: p for n, p in backbone.dit.named_parameters() if ".lora_" in n}

    def score_and_save(step: int, history: list, best: float) -> float:
        raw_head = {k: v.detach().clone() for k, v in inner.state_dict().items()}
        raw_lora = backbone.lora_state_dict()
        raw = validate(backbone, inner, val_set, val_batches, contexts, index, device, accelerator)
        inner.load_state_dict({k: v.to(raw_head[k].dtype) for k, v in ema_head.items()}, strict=False)
        backbone.load_lora(ema_lora)
        ema = validate(backbone, inner, val_set, val_batches, contexts, index, device, accelerator)
        candidates = {"raw": (raw, raw_head, raw_lora),
                      "ema": (ema, {k: v.detach().clone() for k, v in inner.state_dict().items()},
                              {k: v.cpu() for k, v in ema_lora.items()})}
        inner.load_state_dict(raw_head)
        backbone.load_lora(raw_lora)
        accelerator.print(f"step {step} val_mse raw {raw:.5f} ema {ema:.5f}")
        weights = min(candidates, key=lambda k: candidates[k][0])
        score, head_state, lora_state = candidates[weights]
        if accelerator.is_main_process:
            history.append({"step": step, "val_mse": raw, "val_mse_ema": ema})
            with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
                json.dump(history, f, indent=2)
            config = {**vars(args), **{k: getattr(args, k) for k in HEAD_KEYS}}
            meta = dict(step=step, weights=weights, val_mse=score)
            save_policy(os.path.join(args.output_dir, "last.safetensors"), head_state, lora_state, config, **meta)
            if args.keep_every and step % args.keep_every == 0:
                save_policy(os.path.join(args.output_dir, f"step-{step}.safetensors"),
                            head_state, lora_state, config, **meta)
                for source, (value, hs, ls) in candidates.items():
                    save_policy(os.path.join(args.output_dir, f"step-{step}-{source}.safetensors"),
                                hs, ls, config, step=step, weights=source, val_mse=value)
            if score < best:
                save_policy(os.path.join(args.output_dir, "best.safetensors"), head_state, lora_state, config, **meta)
        return min(best, score)

    step, best, history, started = 0, float("inf"), [], time.time()
    accumulated = 0
    while step < args.max_steps:
        for batch in loader:
            with accelerator.accumulate(head):
                paired = "rgb_static2" in batch
                if paired:
                    batch = pair_views(batch)
                context = contexts[torch.tensor([index[p] for p in batch["prompt"]], device=device)]
                features = backbone(encode_batch(backbone, batch), context)
                loss = head(features, context, batch["state"].to(device), batch["action"].to(device),
                            pair_consistency=args.pair_consistency if paired else 0.0)
                accelerator.backward(loss)
                accumulated += 1
                if accelerator.sync_gradients:
                    # Accelerate divides by the configured count even for a shorter epoch-end group.
                    if accumulated != args.gradient_accumulation_steps:
                        scale = args.gradient_accumulation_steps / accumulated
                        for p in list(head.parameters()) + lora_params:
                            if p.grad is not None:
                                p.grad.mul_(scale)
                    accumulated = 0
                    if accelerator.num_processes > 1:
                        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in lora_params]
                        flat = torch.cat([g.reshape(-1) for g in grads])
                        torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.AVG)
                        offset = 0
                        for p, g in zip(lora_params, grads):
                            p.grad = flat[offset:offset + g.numel()].view_as(p).clone()
                            offset += g.numel()
                    accelerator.clip_grad_norm_(list(head.parameters()) + lora_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if not accelerator.sync_gradients:
                continue
            step += 1
            scheduler.step()
            decay = min(args.ema_decay, (1 + step) / (10 + step))  # warm-up of the average
            with torch.no_grad():
                live = inner.state_dict()
                for k, v in ema_head.items():
                    v.mul_(decay).add_(live[k].detach().float(), alpha=1 - decay)
                for k, v in ema_lora.items():
                    v.mul_(decay).add_(lora_named[k].detach().float(), alpha=1 - decay)
            if step % args.log_every == 0:
                accelerator.print(f"step {step}/{args.max_steps} loss {loss.item():.4f} "
                                  f"lr {scheduler.get_last_lr()[0]:.2e} {step / (time.time() - started):.2f} it/s")
            if step % args.val_every == 0 or step == args.max_steps:
                best = score_and_save(step, history, best)
            if step >= args.max_steps:
                break
    accelerator.print(f"done in {(time.time() - started) / 3600:.1f} h, best val_mse {best:.5f}")


if __name__ == "__main__":
    main()
