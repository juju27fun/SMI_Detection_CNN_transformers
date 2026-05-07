"""PatchTST 1D detection backbone.

Adapts the PatchTST design ("A Time Series is Worth 64 Words", Nie et al.,
ICLR 2023) into the P1 ``Backbone1D`` contract. The detection use case
differs from the original classification setting in two ways:

  1. **No CLS token.** We keep the patch sequence as a feature map; the
     downstream YOLO/FCOS/DETR heads consume it as a 1D pyramid level.
     If a single global summary were ever needed (e.g. for a classifier
     branch) we would average the patches (GAP) — never use a CLS token.
  2. **Multi-stride pyramid.** PatchTST is naturally non-hierarchical
     (one patch length, one transformer stack). To produce the canonical
     ``(8, 16, 32)`` strides expected by FCOS, we tap the transformer
     output at stride ``patch_size`` (default 8) and apply two
     stride-2 conv reducers to get strides 16 and 32. Channel width is
     preserved across the three pyramid levels; the base class
     ``proj_channels=256`` projection unifies them downstream.

Default sizing aims for ~1.4 M params, comparable to the small Swin1D
preset; use ``--param-budget`` for matched-capacity comparisons.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from detseg.models.backbones.base import Backbone1D


def _build_sinusoidal_pe(seq_len: int, dim: int) -> torch.Tensor:
    """Return a ``(1, seq_len, dim)`` sinusoidal positional encoding tensor.

    Stateless and parameter-free — re-builds at the input length seen in
    forward, which keeps the backbone fully length-agnostic (decimation
    sweep, variable input length, etc.).
    """
    pe = torch.zeros(seq_len, dim)
    position = torch.arange(0, seq_len, dtype=torch.float32).unsqueeze(1)
    # log-space frequency grid; standard "Attention is All You Need" formula.
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * -(math.log(10000.0) / dim)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)


class _TransformerBlock1D(nn.Module):
    """Pre-norm transformer block: LN -> MHSA -> residual -> LN -> MLP -> residual."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=attn_dropout, batch_first=True,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class _StrideReducer1D(nn.Module):
    """Stride-2 reducer: Conv1d(k=3, s=2, padding=1) + GroupNorm + GELU.

    Keeps the channel count identical so all three pyramid levels share
    the same width, simplifying parameter accounting and matching the
    convention used by every other non-hierarchical backbone in P1.
    """

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        gn_groups = groups if channels % groups == 0 else 1
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, stride=2, padding=1)
        self.norm = nn.GroupNorm(gn_groups, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class PatchTST1DBackbone(Backbone1D):
    """PatchTST as a 1D detection backbone.

    Parameters
    ----------
    in_channels : int, default 1
        Input channel count (1 for the OFI signal).
    patch_size : int, default 8
        Stride of the patch tokeniser. Must equal the smallest pyramid
        stride; the reducers double it twice to reach (16, 32).
    embed_dim : int, default 128
        Per-token width. Must be divisible by ``num_heads``.
    depth : int, default 6
        Number of transformer encoder blocks.
    num_heads : int, default 4
        Attention heads.
    mlp_ratio : float, default 4.0
        Hidden-to-embed ratio in the FFN.
    dropout, attn_dropout : float, default 0.0
        Standard regularisation.
    proj_channels : int, default 256
        Uniform projection width seen by the detection head.
    max_seq_len : int, default 8192
        Cached sinusoidal-PE buffer length. Larger inputs trigger a
        runtime rebuild — kept as a buffer so checkpoints are portable
        across sequence lengths without recompilation.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 8,
        embed_dim: int = 128,
        depth: int = 6,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        proj_channels: int = 256,
        max_seq_len: int = 8192,
    ) -> None:
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )

        # Pyramid: stride patch_size, 2*patch_size, 4*patch_size.
        # Channel width is constant across all three (cascaded reducers).
        strides = (patch_size, patch_size * 2, patch_size * 4)
        feature_channels = (embed_dim, embed_dim, embed_dim)
        super().__init__(
            feature_channels=feature_channels,
            strides=strides,
            proj_channels=proj_channels,
        )

        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)

        # Channel-independent patch tokenisation.
        self.patch_embed = nn.Conv1d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )
        self.patch_norm = nn.LayerNorm(embed_dim)

        # Sinusoidal PE registered as a buffer so it follows .to(device)
        # and AMP without grad. Rebuilt at runtime if the input is longer.
        self.register_buffer(
            "pos_embed",
            _build_sinusoidal_pe(max_seq_len, embed_dim),
            persistent=False,
        )

        self.blocks = nn.ModuleList([
            _TransformerBlock1D(
                dim=embed_dim, num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout, attn_dropout=attn_dropout,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Pyramid: (s=patch_size) -> reducer -> (s=2*patch_size) -> reducer -> (s=4*patch_size)
        self.reducer_16 = _StrideReducer1D(embed_dim)
        self.reducer_32 = _StrideReducer1D(embed_dim)

    def _get_pe(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        cached: torch.Tensor = self.pos_embed
        if seq_len <= cached.size(1):
            return cached[:, :seq_len, :].to(device=device, dtype=dtype)
        # Cold-path: rebuild a longer table on the fly. Not cached so the
        # buffer stays at the constructor-time max_seq_len and checkpoint
        # state_dict size is predictable.
        return _build_sinusoidal_pe(seq_len, self.embed_dim).to(device=device, dtype=dtype)

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        # x: (B, in_channels, L)
        z = self.patch_embed(x)            # (B, E, T) where T = L / patch_size
        z = z.transpose(1, 2)              # (B, T, E)
        z = self.patch_norm(z)
        z = z + self._get_pe(z.size(1), z.device, z.dtype)

        for block in self.blocks:
            z = block(z)
        z = self.norm(z)                    # (B, T, E)

        # Back to channel-first for the projection / reducers.
        c1 = z.transpose(1, 2)              # (B, E, T)            stride = patch_size
        c2 = self.reducer_16(c1)            # (B, E, T/2)          stride = 2*patch_size
        c3 = self.reducer_32(c2)            # (B, E, T/4)          stride = 4*patch_size
        return [c1, c2, c3]
