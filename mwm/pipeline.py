# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio), Apache License 2.0; modified.
"""`WanTI2V`: WAN2.2-TI2V-5B with first-frame conditioning, LoRA training loss, and sampling.

Conditioning (TI2V "fused" mode): latent frame 0 is the clean VAE latent of the first video frame.
Its tokens get timestep 0 inside the DiT, training sets `noise[:, :, 0] = latents[:, :, 0]` (so frame 0's
flow target is 0 and it stays in the loss), and sampling re-pins frame 0 after every step.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .models import lora
from .models.loading import load_dit, load_text_encoder, load_vae
from .models.scheduler import FlowMatchScheduler
from .models.text_encoder import encode_prompts


def split_cells(x, rows, cols):
    """Split the last two dims of `x` into a row-major list of `rows * cols` grid cells."""
    return [cell for row in x.chunk(rows, dim=-2) for cell in row.chunk(cols, dim=-1)]


class WanTI2V(torch.nn.Module):
    def __init__(self, dit=None, vae=None, tokenizer=None, text_encoder=None, device="cuda", dtype=torch.bfloat16):
        super().__init__()
        self.dit, self.vae, self.text_encoder, self.tokenizer = dit, vae, text_encoder, tokenizer
        self.device, self.dtype = torch.device(device), dtype
        self.scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0)
        self.scheduler.set_timesteps(1000, training=True)

    @classmethod
    def from_pretrained(cls, model_root, *, dit=True, vae=True, text_encoder=False, device="cuda",
                        dtype=torch.bfloat16) -> "WanTI2V":
        """Load components from `<model_root>/Wan-AI/Wan2.2-TI2V-5B/`; absent components are None."""
        tokenizer, encoder = load_text_encoder(model_root, device, dtype) if text_encoder else (None, None)
        return cls(dit=load_dit(model_root, device, dtype) if dit else None,
                   vae=load_vae(model_root, device, dtype) if vae else None,
                   tokenizer=tokenizer, text_encoder=encoder, device=device, dtype=dtype)

    # ---------------------------------------------------------------- encoders
    def encode_prompt(self, prompts: list[str]) -> torch.Tensor:
        """Prompts -> T5 context [B,512,4096]."""
        return encode_prompts(self.tokenizer, self.text_encoder, list(prompts), self.device)

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """[B,3,T,H,W] in [-1,1] -> latents [B,48,(T-1)//4+1,H/16,W/16]."""
        return self.vae.encode(video.to(device=self.device, dtype=self.dtype))

    @torch.no_grad()
    def decode_video(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents -> [B,3,T,H,W] in [-1,1]."""
        return self.vae.decode(latents.to(device=self.device, dtype=self.dtype))

    # ---------------------------------------------------------------- LoRA
    def add_lora(self, rank=32, target_modules=lora.TARGET_MODULES, checkpoint: str | None = None):
        """Inject trainable LoRA adapters into the DiT (optionally resuming from a `step-*.safetensors`)."""
        state_dict = load_file(checkpoint) if checkpoint else None
        self.dit = lora.add_lora(self.dit, rank, target_modules, dtype=self.dtype, checkpoint=state_dict)
        return self

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return lora.lora_state_dict(self.dit)

    def load_lora(self, path: str, alpha: float = 1.0):
        """Merge a LoRA checkpoint into the DiT weights (inference)."""
        lora.merge_lora(self.dit, load_file(path), alpha=alpha, device=self.device, dtype=self.dtype)
        return self

    # ---------------------------------------------------------------- training
    def training_loss(self, latents, context, cell_grid: tuple[int, int] | None = None,
                      cell_names: list[str] | None = None, *, noise=None, timestep_id=None,
                      use_gradient_checkpointing=True) -> dict[str, torch.Tensor]:
        """Flow-matching loss with one random timestep for the whole batch.

        With `cell_grid=(rows, cols)` the
        result also holds detached per-cell losses `loss/<name>` (no training weight, as before).
        `noise` and `timestep_id` exist for tests; by default they are drawn at random.
        """
        latents = latents.to(device=self.device, dtype=self.dtype)
        context = context.to(device=self.device, dtype=self.dtype)
        sched = self.scheduler
        if timestep_id is None:
            timestep_id = torch.randint(0, sched.num_train_timesteps, (1,))
        # The bf16 cast is part of the trained behaviour (see scheduler.py).
        timestep = sched.timesteps[timestep_id].to(dtype=self.dtype, device=self.device)
        noise = torch.randn_like(latents) if noise is None else noise.to(device=self.device, dtype=self.dtype).clone()
        noise[:, :, 0:1] = latents[:, :, 0:1]

        noisy = sched.add_noise(latents, noise, timestep)
        target = sched.training_target(latents, noise)
        pred = self.dit(noisy, timestep, context, use_gradient_checkpointing=use_gradient_checkpointing)

        out = {"loss": F.mse_loss(pred.float(), target.float()) * sched.training_weight(timestep)}
        if cell_grid is not None:
            rows, cols = cell_grid
            names = cell_names or [f"cell{i}" for i in range(rows * cols)]
            for name, p, t in zip(names, split_cells(pred.detach(), rows, cols), split_cells(target, rows, cols)):
                out[f"loss/{name}"] = F.mse_loss(p.float(), t.float())
        return out

    def forward(self, *args, **kwargs):
        """Alias of `training_loss`, so DDP/accelerate wrappers can call the module directly."""
        return self.training_loss(*args, **kwargs)

    # ---------------------------------------------------------------- sampling
    @torch.no_grad()
    def generate(self, first_frame_latents, context, num_frames=17, num_inference_steps=20, seed=1) -> torch.Tensor:
        """Sample latents given frame-0 latents [B,48,1,h,w] and context [B,512,4096] (cfg 1, shift 5).

        Every batch item starts from the same noise, `torch.randn` on a CPU generator seeded with `seed`,
        exactly like the old per-clip evaluation. Batch 1 reproduces the old sampler bit-exactly; larger
        batches pick different bf16 kernels and drift by ~1% (relative) over the denoising loop.
        """
        if (num_frames - 1) % 4 != 0:
            raise ValueError(f"num_frames must be 4k+1 (VAE temporal stride 4), got {num_frames}")
        first = first_frame_latents.to(device=self.device, dtype=self.dtype)
        context = context.to(device=self.device, dtype=self.dtype)
        b, c, _, h, w = first.shape
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((1, c, (num_frames - 1) // 4 + 1, h, w), generator=generator, dtype=torch.float32)
        latents = noise.to(device=self.device, dtype=self.dtype).expand(b, -1, -1, -1, -1).clone()
        latents[:, :, 0:1] = first

        sched = FlowMatchScheduler(shift=5.0, sigma_min=0.0)
        sched.set_timesteps(num_inference_steps, shift=5.0)
        for t in sched.timesteps:
            pred = self.dit(latents, t.unsqueeze(0).to(dtype=self.dtype, device=self.device), context)
            latents = sched.step(pred, t, latents)
            latents[:, :, 0:1] = first
        return latents
