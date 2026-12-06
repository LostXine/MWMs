"""WAN2.2-TI2V-5B as the policy's feature extractor.

The observed frame is placed in the 2x3 CALVIN grid (RGB cells filled, flow and depth cells black, as in the
video model's frame 0), VAE-encoded, and put at latent frame 0 of a 17-frame clip whose other 4 latent frames
are fixed noise (seed 42) at evaluation, or per-sample random noise during training when configured. One DiT pass at the first denoising step (t = 1000) follows, and the output of the
last block, [B, 5, 96, 3072], is the feature map: the observation plus WAN's first guess of the future.

The DiT carries a LoRA adapter (configurable rank on q,k,v,o,ffn.0,ffn.2 of every block) kept in float32 and run under
bf16 autocast, both in training and at inference: folding it into the bf16 weights would change the features.
"""

from __future__ import annotations

import torch
from einops import rearrange
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file

from mwm.data.vae_input import normalize_vae_input
from mwm.models import lora as lora_utils
from mwm.models.dit import sinusoidal_embedding_1d
from mwm.models.loading import load_dit, load_vae
from mwm.models.scheduler import FlowMatchScheduler

GRID_HEIGHT, GRID_WIDTH = 256, 384  # 2x3 grid of 128x128 cells
NUM_FRAMES = 17
NOISE_SEED = 42


def build_panel(rgb_static: torch.Tensor, rgb_gripper: torch.Tensor) -> torch.Tensor:
    """Two uint8 [128,128,3] camera frames -> float [3,256,384] grid in [0,1]: RGB left column, other cells 0."""
    cells = [x.permute(2, 0, 1).float() / 255.0 for x in (rgb_static, rgb_gripper)]
    zero = torch.zeros_like(cells[0])
    return torch.cat([torch.cat([cell, zero, zero], dim=-1) for cell in cells], dim=-2).clamp(0, 1)


class WanFeatures(torch.nn.Module):
    def __init__(self, model_root: str, lora_path: str | None = None, layer: int = 29, lora_rank: int = 32,
                 lora_targets=lora_utils.TARGET_MODULES, device="cuda", dtype=torch.bfloat16,
                 legacy_calvin_normalization: bool = False):
        super().__init__()
        self.device, self.dtype, self.layer = torch.device(device), dtype, layer
        self.legacy_calvin_normalization = legacy_calvin_normalization
        self.vae = load_vae(model_root, self.device, dtype)
        self.vae.decoder = self.vae.conv2 = None  # only encoding is used; frees ~1.1 GB (two eval shards per GPU)
        torch.cuda.empty_cache()
        dit = load_dit(model_root, self.device, dtype)
        dit.requires_grad_(False)
        # Adapter in float32 master weights, alpha = rank (scale 1); only blocks up to `layer` get one.
        blocks = "|".join(str(i) for i in range(layer + 1))
        names = "|".join(t.replace(".", r"\.") for t in lora_targets)
        config = LoraConfig(r=lora_rank, lora_alpha=lora_rank, target_modules=rf"blocks\.({blocks})\.(.*\.)?({names})")
        self.dit = inject_adapter_in_model(config, dit)
        for param in self.lora_parameters():
            param.data = param.data.to(device=self.device, dtype=torch.float32)
        if lora_path:
            self.load_lora(load_file(lora_path), allow_rank_expansion=True)
        self.dit.eval()

        sched = FlowMatchScheduler(shift=5.0, sigma_min=0.0)
        sched.set_timesteps(1, shift=5.0)
        self.timestep = sched.timesteps[0:1].to(dtype=dtype, device=self.device)  # 1000
        latent_frames = (NUM_FRAMES - 1) // 4 + 1
        generator = torch.Generator("cpu").manual_seed(NOISE_SEED)
        noise = torch.randn((1, 48, latent_frames, GRID_HEIGHT // 16, GRID_WIDTH // 16), generator=generator)
        self.noise = noise.to(device=self.device, dtype=dtype)
        self.noise_generator: torch.Generator | None = None

    # ---------------------------------------------------------------- LoRA
    def lora_parameters(self) -> list[torch.nn.Parameter]:
        return [p for n, p in self.dit.named_parameters() if ".lora_" in n]

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        """float32 CPU copies, keyed like the video LoRA checkpoints (`blocks.0.self_attn.q.lora_A.default.weight`)."""
        return {n: p.detach().float().cpu() for n, p in self.dit.named_parameters() if ".lora_" in n}

    def load_lora(self, state: dict[str, torch.Tensor], *, allow_rank_expansion: bool = False) -> None:
        params = {n: p for n, p in self.dit.named_parameters() if ".lora_" in n}
        if set(state) != set(params):
            raise KeyError(f"LoRA tensors do not match the adapter: {len(set(params) - set(state))} missing, "
                           f"{len(set(state) - set(params))} unexpected (rank or targets differ?)")
        # Validate the entire checkpoint before copying any weights.
        for name, value in state.items():
            target = params[name]
            if (not isinstance(value, torch.Tensor) or value.ndim != 2 or not value.is_floating_point()
                    or value.layout != torch.strided):
                raise ValueError(f"{name}: expected a dense floating-point matrix")
            axis = 0 if ".lora_A." in name else 1
            if (value.shape[axis] == 0 or value.shape != target.shape and (
                    not allow_rank_expansion or value.shape[axis] > target.shape[axis]
                    or value.shape[1 - axis] != target.shape[1 - axis])):
                raise ValueError(f"{name}: file {tuple(value.shape)} does not fit adapter {tuple(target.shape)}")
            if ".lora_A." in name:
                partner = state[name.replace(".lora_A.", ".lora_B.")]
                if isinstance(partner, torch.Tensor) and partner.ndim == 2 and value.shape[0] != partner.shape[1]:
                    raise ValueError(f"{name}: LoRA A/B ranks differ")
        with torch.no_grad():
            for name, value in state.items():
                target = params[name]
                value = value.to(target.device, target.dtype)
                if value.shape == target.shape:
                    target.copy_(value)
                    continue
                axis = 0 if ".lora_A." in name else 1
                if axis == 0:
                    target[:value.shape[0]].copy_(value)  # extra A rows retain random initialization
                else:
                    target[:, :value.shape[1]].copy_(value)
                    target[:, value.shape[1]:].zero_()  # extra ranks contribute zero at initialization

    # ---------------------------------------------------------------- features
    @torch.no_grad()
    def encode(self, panels: torch.Tensor) -> torch.Tensor:
        """Grids [B,3,256,384] in [0,1] -> first-frame latents [B,48,1,16,24], one image at a time."""
        images = normalize_vae_input(panels.to(self.device), self.dtype,
                                     legacy_calvin_normalization=self.legacy_calvin_normalization).unsqueeze(2)
        return torch.cat([self.vae.encode(image.unsqueeze(0)) for image in images])

    def forward(self, first_frame: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """First-frame latents [B,48,1,16,24] and T5 context [B,512,4096] -> block features [B,5,96,3072].

        Keeps the graph (with per-block gradient checkpointing) when gradients are enabled, for training.
        """
        with torch.autocast(device_type=self.device.type, dtype=self.dtype):
            return self._forward(first_frame, context)

    def _forward(self, first_frame, context):
        dit, dtype = self.dit, self.dtype
        first = first_frame.to(self.device, dtype)
        if self.noise_generator is None:
            latents = self.noise.repeat(first.shape[0], 1, 1, 1, 1)
        else:
            latents = torch.randn((first.shape[0], *self.noise.shape[1:]), generator=self.noise_generator,
                                  dtype=torch.float32).to(self.device, dtype)
        latents[:, :, 0:1] = first
        f, h, w = latents.shape[2], latents.shape[3] // 2, latents.shape[4] // 2
        # Same computation as `WanDiT.forward` up to block `layer` (frame 0 at timestep 0, see there).
        timestep = torch.concat([
            torch.zeros((1, h * w), dtype=dtype, device=self.device),
            torch.ones((f - 1, h * w), dtype=dtype, device=self.device) * self.timestep,
        ]).flatten()
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
        context = dit.text_embedding(context.to(self.device, dtype))
        x = rearrange(dit.patch_embedding(latents), "b c f h w -> b (f h w) c").contiguous()
        freqs = torch.cat([
            dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        for block in dit.blocks[:self.layer + 1]:
            if torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, context, t_mod, freqs, use_reentrant=False)
            else:
                x = block(x, context, t_mod, freqs)
        return x.reshape(x.shape[0], f, h * w, x.shape[-1])

