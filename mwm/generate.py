"""Generate clips with WAN2.2-TI2V-5B + LoRA from the first frame of evaluation windows.

    python -m mwm.generate --config configs/calvin/generate.yaml --lora outputs/calvin_lora/step-64000.safetensors \
        --output outputs/calvin_step64000.h5 [--num_inference_steps 20] [--seed 1] [--max_windows N]

Output H5: `episodes/<key>/video` float32 [T,H,W,3] in [0,1] and `episodes/<key>/latents` float32 [48,t,h,w], with
attrs `key`, `prompt`, `lora`, `seed`, `num_inference_steps` (a key like `validation/12/8` becomes nested groups).
All latents are sampled first and then decoded with the DiT freed, since DiT + VAE decoding do not fit in 12 GB
together.

Sampling runs one clip at a time to preserve the old sampler's batch size: bf16 kernels differ with batch size
(~1% after 20 steps). Input normalization scales in float32 before casting to bf16 by default;
`--legacy_calvin_normalization` restores the old CALVIN order, which scaled in bf16.
For several GPUs, start one process per GPU with `--rank r --world_size N` (see
scripts/calvin/03_generate.sh); each writes `<output stem>_rank<r>.h5`, and `--merge` joins them into `<output>`.
Clips already in `<output>` or in the process's own rank file are skipped, so a restarted run resumes; resuming
with a different LoRA, seed or step count is an error.

The CALVIN source and shared flags are defined in `mwm/tasks.py`.
"""

from __future__ import annotations

import argparse
import json
import os

import h5py
import numpy as np
import torch

from mwm.config import parse_args
from mwm.data.vae_input import video_to_vae
from mwm.provenance import (ensure_h5_manifest, ensure_manifest, file_identity, model_identity,
                            read_h5_manifest, run_manifest, text_identity)
from mwm.tasks import add_rank_args, add_source_args, calvin_source, h5_keys, rank_files, rank_path


# ------------------------------------------------------------------ prediction H5 files
def write_clip(path: str, key: str, **data):
    """Write arrays (`latents`, `video`) and scalar/string attrs of one clip."""
    with h5py.File(path, "a") as f:
        group = f.require_group("episodes").require_group(key)
        group.attrs["key"] = key
        if "_mwm/provenance" in f:
            group.attrs["run_id"] = json.loads(f["_mwm/provenance"].asstr()[()])["run_id"]
        # Commit metadata before exposing any dataset as finished.
        for name, value in data.items():
            if np.isscalar(value):
                group.attrs[name] = value
        for name, value in data.items():
            if not np.isscalar(value):
                pending = "_pending_" + name
                if pending in group:
                    del group[pending]
                group.create_dataset(pending, data=value, chunks=(1,) + value.shape[1:], compression="lzf")
                f.flush()
                group.move(pending, name)


def check_prediction_file(path: str, manifest: dict):
    if not os.path.exists(path):
        return
    if read_h5_manifest(path) != manifest:
        raise ValueError(f"{path}: run provenance differs; cannot resume or merge")
    keys = set(h5_keys(path, "latents")) | set(h5_keys(path))
    allowed = set(manifest["settings"]["keys"])
    with h5py.File(path, "r") as f:
        for key in keys:
            if key not in allowed or f[f"episodes/{key}"].attrs.get("run_id") != manifest["run_id"]:
                raise ValueError(f"{path}: invalid prediction provenance for {key}")


def _check_duplicate(a, b, key):
    """Duplicates from interrupted merges are safe only when their shared payloads agree."""
    for name in set(a) & set(b):
        if a[name].shape != b[name].shape or not np.array_equal(a[name][()], b[name][()]):
            raise ValueError(f"conflicting duplicate prediction: {key}/{name}")
    for name in set(a.attrs) & set(b.attrs):
        if a.attrs[name] != b.attrs[name]:
            raise ValueError(f"conflicting duplicate prediction attribute: {key}/{name}")


def merge_rank_files(output: str):
    """Copy finished clips from the rank files into `<output>`.

    A rank file is deleted only when all of its clips are finished; a file with sampled but undecoded clips is kept
    so that rank can resume.
    """
    paths = ([output] if os.path.exists(output) else []) + rank_files(output)
    if not paths:
        raise ValueError(f"no prediction files for {output}")
    manifest = read_h5_manifest(paths[0])
    # Validate every file and every overlapping clip before changing the destination or removing any part.
    seen = {}
    for path in paths:
        check_prediction_file(path, manifest)
        for key in set(h5_keys(path, "latents")) | set(h5_keys(path)):
            for previous in seen.get(key, []):
                with h5py.File(previous, "r") as a, h5py.File(path, "r") as b:
                    _check_duplicate(a[f"episodes/{key}"], b[f"episodes/{key}"], key)
            seen.setdefault(key, []).append(path)
    ensure_manifest(output + ".run.json", manifest)
    ensure_h5_manifest(output, manifest)
    with h5py.File(output, "a") as out:
        episodes = out.require_group("episodes")
        for path in rank_files(output):
            finished = h5_keys(path)
            with h5py.File(path, "r") as f:
                for key in finished:
                    if key in episodes and "video" in episodes[key]:
                        continue
                    pending = out.require_group("_mwm/merge_pending")
                    if "clip" in pending:
                        del pending["clip"]
                    f.copy(f"episodes/{key}", pending, name="clip")
                    out.flush()
                    if key in episodes:
                        del episodes[key]  # matching unfinished clip from an earlier single-process run
                    if "/" in key:
                        episodes.require_group(key.rsplit("/", 1)[0])
                    out.move(pending["clip"].name, f"episodes/{key}")
            unfinished = set(h5_keys(path, "latents")) - set(finished)
            if unfinished:
                print(f"keeping {path}: {len(unfinished)} clips are not decoded yet")
            else:
                out.flush()
                os.remove(path)
    print(f"merged into {output}: {len(h5_keys(output))} clips")


# ------------------------------------------------------------------ generation
def vae_to_video(decoded: torch.Tensor) -> np.ndarray:
    """[1,3,T,H,W] in [-1,1] -> float32 [T,H,W,3] in [0,1].

    The scaling runs in the decoder dtype (bf16) before the float32 cast, like the old sampler's output.
    """
    return ((decoded[0] + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0).to(device="cpu", dtype=torch.float32).numpy()


def encode_contexts(model_root: str, prompts: list[str], device) -> dict[str, torch.Tensor]:
    """Encode prompts one at a time with T5 (then free it; T5 and the DiT do not fit together on 12 GB)."""
    from mwm.pipeline import WanTI2V
    pipe = WanTI2V.from_pretrained(model_root, dit=False, vae=False, text_encoder=True, device=device)
    contexts = {p: pipe.encode_prompt([p])[0].cpu() for p in dict.fromkeys(prompts)}
    del pipe
    torch.cuda.empty_cache()
    return contexts


def generation_manifest(args, source) -> dict:
    return run_manifest({
        "kind": "video_generation", "version": 3, "source": source.provenance, "keys": source.keys(),
        "lora": file_identity(args.lora) if args.lora else None,
        "model": model_identity(args.model_root, text_encoder=args.text_encoder),
        "text": {"encoder": True} if args.text_encoder else text_identity(args.text_cache),
        "seed": args.seed, "num_inference_steps": args.num_inference_steps,
        "vae_tiled": False,
        "vae_normalization": ("bfloat16_before_scaling" if args.legacy_calvin_normalization
                              else "float32_before_bfloat16"),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_source_args(parser)
    parser.add_argument("--lora", help="LoRA checkpoint (step-N.safetensors), merged with alpha 1.")
    parser.add_argument("--output", required=True, help="Output H5 of predicted clips.")
    parser.add_argument("--text_encoder", action="store_true", help="Encode prompts with T5 instead of --text_cache.")
    parser.add_argument("--legacy_calvin_normalization", action=argparse.BooleanOptionalAction, default=False,
                        help="[calvin] Cast VAE inputs to bf16 before scaling, matching the original implementation.")
    add_rank_args(parser)
    parser.add_argument("--merge", action="store_true",
                        help="Only merge rank files into --output. Do not run while ranks are still writing.")
    args = parse_args(parser, argv)
    if args.merge:
        return merge_rank_files(args.output)
    if args.source != "calvin":
        parser.error("--source must be calvin")
    if args.max_windows < 0 or args.world_size < 1 or not 0 <= args.rank < args.world_size:
        parser.error("invalid max_windows/rank/world_size")
    if not args.text_encoder and not args.text_cache:
        parser.error("--text_cache or --text_encoder is required")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out_path = rank_path(args.output, args.rank) if args.world_size > 1 else args.output
    settings = {"lora": os.path.abspath(args.lora) if args.lora else "", "seed": args.seed,
                "num_inference_steps": args.num_inference_steps}
    source = calvin_source(args)
    manifest = generation_manifest(args, source)
    ensure_manifest(args.output + ".run.json", manifest, artifacts=[args.output, *rank_files(args.output)])
    for path in dict.fromkeys([args.output, out_path]):  # other ranks' files may be open for writing
        check_prediction_file(path, manifest)
    done = set(h5_keys(args.output)) | set(h5_keys(out_path))
    keys = source.keys()[:args.max_windows or None][args.rank::args.world_size]
    keys = [k for k in keys if k not in done]
    has_latents = set(h5_keys(out_path, "latents"))
    to_sample = [k for k in keys if k not in has_latents]
    print(f"[rank {args.rank}/{args.world_size}] {len(keys)} clips to write, {len(to_sample)} to sample -> {out_path}")
    if not keys:
        if args.world_size == 1 and rank_files(args.output):
            merge_rank_files(args.output)
        return

    # Contexts are resolved for every window before any model is loaded.
    if args.text_encoder:
        context_keys = {k: source.prompt(k) for k in to_sample}
    else:
        context_keys = {k: source.prompt(k) for k in to_sample}
    device = f"cuda:{os.environ.get('LOCAL_RANK', 0)}"
    torch.cuda.set_device(device)
    if not to_sample:
        contexts = {}  # decoding only
    elif args.text_encoder:
        contexts = encode_contexts(args.model_root, list(context_keys.values()), device)
    else:
        from mwm.data.text_cache import load_text_cache
        contexts = load_text_cache(args.text_cache)
        missing = sorted({c for c in context_keys.values() if c not in contexts})
        if missing:
            raise KeyError(f"{len(missing)} text contexts are missing from {args.text_cache}, e.g. {missing[0]!r}")
    from mwm.pipeline import WanTI2V
    pipe = WanTI2V.from_pretrained(args.model_root, dit=bool(to_sample), vae=True, device=device)
    if args.lora and to_sample:
        pipe.load_lora(args.lora, alpha=1.0)
    ensure_h5_manifest(out_path, manifest)

    # Pass 1: sample latents. Pass 2: decode them without the DiT (DiT + VAE decoding exceed 12 GB).
    for i, key in enumerate(to_sample):
        item = source.get(key)
        video = item["video"]
        first = pipe.encode_video(video_to_vae(video[:1], legacy_calvin_normalization=args.legacy_calvin_normalization))
        latents = pipe.generate(first, contexts.get(context_keys[key])[None], num_frames=video.shape[0],
                                num_inference_steps=args.num_inference_steps, seed=args.seed)
        write_clip(out_path, key, latents=latents[0].float().cpu().numpy(), prompt=item["prompt"], **settings)
        print(f"[rank {args.rank}] sampled {i + 1}/{len(to_sample)} {key}", flush=True)
    pipe.dit = None
    torch.cuda.empty_cache()
    for i, key in enumerate(keys):
        with h5py.File(out_path, "r") as f:
            latents = torch.from_numpy(f[f"episodes/{key}/latents"][()])[None].to(torch.bfloat16)
        write_clip(out_path, key, video=vae_to_video(pipe.decode_video(latents)))
        print(f"[rank {args.rank}] decoded {i + 1}/{len(keys)} {key}", flush=True)
    if args.world_size == 1 and rank_files(args.output):
        merge_rank_files(args.output)


if __name__ == "__main__":
    main()
