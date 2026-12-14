"""Unified Conditional Latent-Space JEPA Predictor.

Predicts target representations in the shared JEPA embedding space without
pixel or token reconstruction. One shared predictor handles BOTH:
  - Cross-modal latent prediction: P(Z_m, route=(m -> n)) -> Z_hat_{m->n}
  - Temporal world-model prediction: P(Z_{V_t}, route=(V -> V), action=a_t) -> Z_hat_{V_{t+1}}
"""

from __future__ import annotations

import torch
from torch import nn


MODALITY_TO_ID = {"vision": 0, "text": 1, "sensor": 2}


class AdaLNBlock(nn.Module):
    """Residual MLP block with Adaptive LayerNorm conditioned on routing/action vector."""

    def __init__(self, dim: int, cond_dim: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 3 * dim),
        )
        # Zero-init gate for stable early optimization
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.modulation(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class ConditionalJEPAPredictor(nn.Module):
    """Shared conditional JEPA predictor across all modality pairs and world transitions."""

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 192,
        depth: int = 3,
        action_dim: int = 2,
        num_modalities: int = 3,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.src_mod_embed = nn.Embedding(num_modalities, hidden_dim)
        self.dst_mod_embed = nn.Embedding(num_modalities, hidden_dim)
        # Distinguish cross-modal (0) vs temporal action-conditioned (1) queries
        self.query_type_embed = nn.Embedding(2, hidden_dim)
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim, hidden_dim) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        z_src: torch.Tensor,
        src_mod: str,
        dst_mod: str,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = z_src.size(0)
        device = z_src.device
        src_id = torch.full((b,), MODALITY_TO_ID[src_mod], dtype=torch.long, device=device)
        dst_id = torch.full((b,), MODALITY_TO_ID[dst_mod], dtype=torch.long, device=device)
        is_temporal = action is not None
        q_id = torch.full((b,), 1 if is_temporal else 0, dtype=torch.long, device=device)

        cond = self.src_mod_embed(src_id) + self.dst_mod_embed(dst_id) + self.query_type_embed(q_id)
        if action is not None:
            cond = cond + self.action_encoder(action)

        h = self.in_proj(z_src)
        for blk in self.blocks:
            h = blk(h, cond)
        out = self.out_proj(self.out_norm(h))
        # Residual shortcut helps temporal transitions while cross-modal routes stay flexible
        return z_src + out if src_mod == dst_mod else out
