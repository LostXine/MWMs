"""Transformer action head over WAN DiT features.

Token sequence, all projected to `hidden` and processed with full self-attention:

    [ language (16) | DiT block features (T*HW) | robot state (1) | action queries (chunk) ]

The chunk is read off the action-query positions as a per-dimension classification over `bins` uniform bins
on [-1, 1]; inference takes each argmax bin's centre. Parameter names match the saved policy checkpoints directly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


class ActionHead(nn.Module):
    def __init__(self, feature_dim: int = 3072, lang_dim: int = 4096, state_dim: int = 15, action_dim: int = 7,
                 chunk: int = 17, hidden: int = 768, depth: int = 6, heads: int = 12, lang_tokens: int = 16,
                 state_fourier: int = 0, bins: int = 256, feature_mlp: int = 0):
        super().__init__()
        self.chunk, self.action_dim, self.bins = chunk, action_dim, bins
        self.lang_tokens, self.state_fourier = lang_tokens, state_fourier
        self.feature_proj = (nn.Sequential(nn.Linear(feature_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
                             if feature_mlp else nn.Linear(feature_dim, hidden))
        self.layer_emb = nn.Parameter(torch.zeros(1, 1, hidden))
        self.lang_proj = nn.Linear(lang_dim, hidden)
        self.state_proj = nn.Linear(state_dim * (1 + 2 * state_fourier), hidden)
        self.register_buffer("_state_freqs", 2.0 ** torch.arange(state_fourier).float() * math.pi, persistent=False)
        self.action_pos = nn.Parameter(torch.randn(1, chunk, hidden) * 0.02)
        self.action_query = nn.Parameter(torch.randn(1, chunk, hidden) * 0.02)
        self.blocks = nn.ModuleList([Block(hidden, heads) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(hidden)
        self.action_out = nn.Linear(hidden, action_dim * bins)
        edges = torch.linspace(-1.0, 1.0, bins + 1)
        self.register_buffer("_bin_centers", (edges[:-1] + edges[1:]) / 2, persistent=False)

    def _language(self, context: torch.Tensor) -> torch.Tensor:
        """T5 context [B,512,4096] -> [B,16,hidden] by average pooling over the (right-padded) positions."""
        context = context.to(self.lang_proj.weight.dtype)
        pooled = F.adaptive_avg_pool1d(context.transpose(1, 2), self.lang_tokens).transpose(1, 2)
        return self.lang_proj(pooled)

    def _state(self, state: torch.Tensor) -> torch.Tensor:
        """Robot state [B,15] -> one token: raw state plus `state_fourier` bands (sin, cos of 2^k * pi * x)."""
        scaled = state.float().unsqueeze(-1) * self._state_freqs
        features = torch.cat([state.float(), scaled.sin().flatten(-2), scaled.cos().flatten(-2)], dim=-1)
        return self.state_proj(features.to(self.state_proj.weight.dtype)).unsqueeze(1)

    def logits(self, features: torch.Tensor, context: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """features [B,T,HW,C] (DiT tokens), context [B,512,4096], state [B,15] -> logits [B,chunk,7,bins]."""
        proj = self.feature_proj[0] if isinstance(self.feature_proj, nn.Sequential) else self.feature_proj
        visual = self.feature_proj(features.flatten(1, 2).to(proj.weight.dtype)) + self.layer_emb
        queries = self.action_query.expand(context.shape[0], -1, -1) + self.action_pos
        x = torch.cat([self._language(context), visual, self._state(state), queries], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.action_out(self.norm_out(x[:, -self.chunk:])).unflatten(-1, (self.action_dim, self.bins))

    def forward(self, features, context, state, actions: torch.Tensor, pair_consistency: float = 0.0) -> torch.Tensor:
        """Training loss: cross-entropy of every (step, dimension) against the bin holding the target action.

        pair_consistency > 0: the batch is [view 1; view 2], two augmentations of the same samples. The
        cross-entropy averages over both halves, and the weighted symmetric KL divergence between the halves'
        per-bin distributions (mean over samples, steps and dimensions) is added."""
        if not math.isfinite(pair_consistency) or pair_consistency < 0:
            raise ValueError("pair_consistency must be finite and nonnegative")
        if pair_consistency and (features.shape[0] == 0 or features.shape[0] % 2):
            raise ValueError("pair_consistency requires an even, nonempty batch of paired views")
        if not torch.isfinite(actions).all():
            raise ValueError("action targets must be finite")
        logits = self.logits(features, context, state).float()
        target = ((actions.float().clamp(-1.0, 1.0) + 1.0) / 2.0 * self.bins).long().clamp(0, self.bins - 1)
        per = F.cross_entropy(logits.reshape(-1, self.bins), target.reshape(-1), reduction="none").view_as(target)
        steps = torch.full((self.chunk,), 1.0 / self.chunk, device=per.device)  # uniform weights over the chunk
        loss = (per.mean(-1) * steps).sum(-1).mean()
        if pair_consistency:
            first, second = logits.log_softmax(-1).chunk(2, dim=0)
            sym_kl = 0.5 * ((first.exp() * (first - second)).sum(-1) + (second.exp() * (second - first)).sum(-1))
            loss = loss + pair_consistency * sym_kl.mean()
        return loss

    @torch.no_grad()
    def predict(self, features, context, state) -> torch.Tensor:
        """Action chunk [B,chunk,7] in [-1,1]: the centre of each dimension's most likely bin."""
        return self._bin_centers[self.logits(features, context, state).float().argmax(-1)].clamp(-1.0, 1.0)
