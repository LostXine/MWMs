"""Policy checkpoints: one safetensors file with the head (`head.*`) and the DiT LoRA (`lora.*`), both float32.

The metadata entry `config` holds the architecture, so a checkpoint rebuilds without any other file.
"""

from __future__ import annotations

import json
import os

from safetensors import safe_open
from safetensors.torch import save_file

from mwm.policy.backbone import WanFeatures
from mwm.policy.head import ActionHead

HEAD_KEYS = ("chunk", "hidden", "depth", "heads", "lang_tokens", "state_fourier", "bins", "feature_mlp")
BACKBONE_KEYS = ("layer", "lora_rank", "lora_targets")


def save_policy(path: str, head_state: dict, lora_state: dict, config: dict, **metadata) -> None:
    tensors = {f"head.{k}": v.detach().float().cpu().contiguous() for k, v in head_state.items()}
    tensors.update({f"lora.{k}": v.detach().float().cpu().contiguous() for k, v in lora_state.items()})
    meta = {"config": json.dumps({k: config.get(k, 0) if k == "feature_mlp" else config[k] for k in HEAD_KEYS + BACKBONE_KEYS}),
            **{k: str(v) for k, v in metadata.items()}}
    tmp = f"{path}.tmp"
    save_file(tensors, tmp, metadata=meta)
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)  # the temporary file is created private
    os.replace(tmp, path)


def read_policy(path: str) -> tuple[dict, dict, dict, dict]:
    """-> (config, head state, LoRA state, other metadata)."""
    head, lora = {}, {}
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = dict(f.metadata())
        for key in f.keys():
            prefix, _, name = key.partition(".")
            if prefix not in ("head", "lora") or not name:
                raise ValueError(f"{path}: unexpected policy tensor key {key!r}; expected head.<name> or lora.<name>")
            (head if prefix == "head" else lora)[name] = f.get_tensor(key)
    config = json.loads(metadata.pop("config"))
    return config, head, lora, metadata


def load_policy(path: str, model_root: str, device="cuda", *,
                legacy_calvin_normalization: bool = False) -> tuple[WanFeatures, ActionHead, dict]:
    """Rebuild the backbone (base DiT + trained LoRA) and the head from a policy checkpoint, in eval mode."""
    config, head_state, lora_state, _ = read_policy(path)
    backbone = WanFeatures(model_root, layer=config["layer"], lora_rank=config["lora_rank"],
                           lora_targets=config["lora_targets"], device=device,
                           legacy_calvin_normalization=legacy_calvin_normalization)
    backbone.load_lora(lora_state)
    head = ActionHead(**{k: config.get(k, 0) if k == "feature_mlp" else config[k] for k in HEAD_KEYS}).to(device)
    head.load_state_dict(head_state)
    return backbone, head.eval(), config
