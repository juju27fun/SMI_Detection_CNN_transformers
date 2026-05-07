"""ConvNeXt-1D backbone: "modernised" CNN mimicking transformer design choices.

1D adaptation of Liu et al., "A ConvNet for the 2020s" (CVPR 2022). Each
block is a depthwise-conv + LayerNorm + inverted-bottleneck MLP with
GELU activations — the conv equivalent of a transformer block. The
backbone is hierarchical (3 stages + stem), matching the Swin-1D
pyramid strides so both can share the FCOS-1D head.

Useful because ConvNeXt is almost universally the "best hybrid" point
on modern Pareto fronts — it lets the paper discuss the
transformer-vs-CNN debate with a middle ground that often beats both
families.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from detseg.models.backbones.base import Backbone1D


class _ConvNeXtBlock(nn.Module):
    """ConvNeXt block: DWconv + LayerNorm + pointwise MLP + residual."""

    def __init__(self, dim: int, drop_path: float = 0.0, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, mlp_ratio * dim)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(mlp_ratio * dim, dim)
        # Gamma layer-scale (small value helps deep ConvNeXts train).
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-6)
        self.drop_path = nn.Dropout(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        residual = x
        x = self.dw(x)
        x = x.transpose(1, 2)  # (B, L, C)
        x = self.norm(x)
        x = self.pw1(x)
        x = self.act(x)
        x = self.pw2(x)
        x = self.gamma * x
        x = x.transpose(1, 2)  # (B, C, L)
        return residual + self.drop_path(x)


class _Downsample1D(nn.Module):
    """Stride-2 downsampler with channel doubling (LN + Conv)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.norm(x).transpose(1, 2)
        return self.conv(x)


class ConvNeXt1DBackbone(Backbone1D):
    """ConvNeXt-1D backbone (3 hierarchical stages).

    Parameters
    ----------
    in_channels : int, default 1
    stem_dim : int, default 64
        Output channels of the stride-4 stem.
    depths : tuple of int, default (3, 3, 6)
        Number of ConvNeXt blocks per stage.
    widths : tuple of int, default (64, 128, 256)
        Channel widths per stage (must match ``stem_dim`` at index 0).
    proj_channels : int, default 256
    """

    def __init__(
        self,
        in_channels: int = 1,
        stem_dim: int = 64,
        depths: tuple = (3, 3, 6),
        widths: tuple = (64, 128, 256),
        proj_channels: int = 256,
    ) -> None:
        if len(depths) != 3 or len(widths) != 3:
            raise ValueError("ConvNeXt-1D uses 3 stages (depths / widths length 3)")
        if widths[0] != stem_dim:
            raise ValueError("widths[0] must equal stem_dim")

        # Stem downsamples by 4 → first stage sits at stride 4.
        # Each of the 3 stages ends with a /2 downsample (to strides 8, 16, 32).
        strides = (8, 16, 32)
        super().__init__(
            feature_channels=widths,
            strides=strides,
            proj_channels=proj_channels,
        )

        # Pyramid layout:
        #   stem   : stride 1 -> 4, in_channels -> widths[0]
        #   stage1 : blocks at stride 4, widths[0]
        #   down1  : stride 4 -> 8, channels preserved
        #   down2  : stride 8 -> 16, channels widths[0] -> widths[1]
        #   stage2 : blocks at stride 16, widths[1]
        #   down3  : stride 16 -> 32, channels widths[1] -> widths[2]
        #   stage3 : blocks at stride 32, widths[2]
        # The pyramid is emitted at strides (8, 16, 32) — i.e. *after* down1
        # (before down2), *after* stage2, and *after* stage3.
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_dim, kernel_size=4, stride=4),
            nn.GroupNorm(8, stem_dim),
        )
        self.stage1 = nn.Sequential(*[_ConvNeXtBlock(widths[0]) for _ in range(depths[0])])
        self.down1 = _Downsample1D(widths[0], widths[0])
        self.down2 = _Downsample1D(widths[0], widths[1])
        self.stage2 = nn.Sequential(*[_ConvNeXtBlock(widths[1]) for _ in range(depths[1])])
        self.down3 = _Downsample1D(widths[1], widths[2])
        self.stage3 = nn.Sequential(*[_ConvNeXtBlock(widths[2]) for _ in range(depths[2])])

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)               # stride 4, widths[0]
        x = self.stage1(x)             # stride 4, widths[0]
        x = self.down1(x)              # stride 8, widths[0]
        c1 = x                         # emit first pyramid level
        x = self.down2(x)              # stride 16 (width doubles)
        x = self.stage2(x)             # stride 16, widths[1]
        c2 = x
        x = self.down3(x)              # stride 32, widths[2]
        x = self.stage3(x)             # stride 32, widths[2]
        c3 = x
        return [c1, c2, c3]


if __name__ == "__main__":
    b = ConvNeXt1DBackbone()
    x = torch.randn(2, 1, 16384)
    outs = b(x)
    for i, o in enumerate(outs):
        print(f"level {i}: shape={tuple(o.shape)}  stride={b.strides[i]}")
    print(f"params={sum(p.numel() for p in b.parameters()):,}")
