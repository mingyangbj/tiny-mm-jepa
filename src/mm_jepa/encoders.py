"""Modality-specific encoders (Vision ViT, Text Transformer, Sensor 1D-ViT) and BN Projectors."""

from __future__ import annotations

import torch
from torch import nn

from mm_jepa.data import VOCAB, VOCAB_SIZE


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block compatible with CPU, CUDA, and Apple Silicon MPS."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.5, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class VisionEncoder(nn.Module):
    """Hybrid Conv-Stem ViT encoder for [B, 3, H, W] images returning raw CLS H_V.

    A lightweight 2-layer convolutional stem extracts crisp local geometry/color
    features into (H/4)x(W/4) tokens, followed by Pre-LN Transformer blocks and
    CLS readout. Preserves the exact ViT CLS + LayerNorm geometry behind a
    BatchNorm projector analyzed in SADL (arXiv:2611.21596).
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        embed_dim: int = 128,
        depth: int = 3,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        num_patches = (image_size // patch_size) ** 2
        mid = max(32, embed_dim // 2)
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, mid, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, 3, H, W] -> patches: [B, N, D]
        x = self.patch_embed(images).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x[:, 0])


class TextEncoder(nn.Module):
    """Transformer encoder for [B, L] token sequences returning raw CLS representation H_T."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        max_len: int = 16,
        embed_dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pad_id = VOCAB["<pad>"]
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=self.pad_id)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len + 1, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, seq_len = tokens.shape
        x = self.token_embed(tokens)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed[:, : seq_len + 1, :]
        pad_mask = tokens.eq(self.pad_id)
        cls_mask = torch.zeros((b, 1), dtype=torch.bool, device=tokens.device)
        full_mask = torch.cat([cls_mask, pad_mask], dim=1)
        for blk in self.blocks:
            x = blk(x, key_padding_mask=full_mask)
        return self.norm(x[:, 0])


class SensorEncoder(nn.Module):
    """1D Patch Transformer encoder for [B, C, L] spatial-kinematic radar arrays returning H_A."""

    def __init__(
        self,
        in_channels: int = 4,
        signal_len: int = 32,
        patch_len: int = 2,
        embed_dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if signal_len % patch_len != 0:
            raise ValueError("signal_len must be divisible by patch_len")
        num_patches = signal_len // patch_len
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, embed_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(embed_dim // 2, embed_dim, kernel_size=patch_len, stride=patch_len),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        x = self.stem(signal).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x[:, 0])


class BNProjector(nn.Module):
    """LeWM/SADL-style MLP projector with BatchNorm1d.

    BatchNorm subtracts the batch mean across samples; as analyzed in SADL
    (arXiv:2611.21596), this makes projector-only regularizers blind to
    mean-dominated encoder collapse unless SADL bridges demand back to H.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int | None = None,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        hidden = hidden_dim or max(in_dim, out_dim) * 2
        if use_batchnorm:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden, bias=False),
                nn.BatchNorm1d(hidden),
                nn.GELU(),
                nn.Linear(hidden, out_dim, bias=False),
                nn.BatchNorm1d(out_dim, affine=True),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, out_dim),
            )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)
