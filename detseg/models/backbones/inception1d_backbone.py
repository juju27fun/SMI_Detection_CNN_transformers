"""1D InceptionTime detection backbone — wrapper around `P0/models/inception1d.py`.

Strips the GAP + feature_layer + classifier head and emits a 3-level feature
pyramid at strides ``(8, 16, 32)``. InceptionTime is stride-preserving, so
we synthesise the pyramid with a cascade of **learned strided convs**
(shared helper from ``fcn1d.py``): each level has its own parameters and
sees a transformation of the previous level, yielding a genuine hierarchical
pyramid for the FCOS head.
"""

from __future__ import annotations

import pathlib
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from detseg.models.backbones.base import Backbone1D
from detseg.models.backbones.fcn1d import _build_cascaded_reducers

# Make P0 importable.
_P0 = pathlib.Path(__file__).resolve().parents[4] / "P0"
if str(_P0) not in sys.path:
    sys.path.insert(0, str(_P0))

from models.inception1d import InceptionTime1D  # noqa: E402


class InceptionTime1DBackbone(Backbone1D):
    """InceptionTime feature extractor emitting a 3-level pyramid.

    Parameters
    ----------
    num_filters : int, default 32
        Per-branch filter count. Module output = ``num_filters * 4``.
    depth : int, default 6
        Number of stacked Inception modules.
    bottleneck_size : int, default 32
    strides : tuple[int, ...], default (8, 16, 32)
    proj_channels : int, default 256
    final_stride : int, optional
        Legacy single-stride knob.
    """

    def __init__(
        self,
        num_filters: int = 32,
        depth: int = 6,
        bottleneck_size: int = 32,
        strides: tuple = (8, 16, 32),
        proj_channels: int = 256,
        final_stride: int | None = None,
    ) -> None:
        if final_stride is not None:
            fs = int(final_stride)
            strides = (max(fs // 4, 1), max(fs // 2, 1), fs)

        raw_channels = num_filters * 4
        super().__init__(
            feature_channels=tuple(raw_channels for _ in strides),
            strides=strides,
            proj_channels=proj_channels,
        )

        full = InceptionTime1D(
            input_length=16384,
            num_classes=2,
            num_filters=num_filters,
            depth=depth,
            bottleneck_size=bottleneck_size,
        )
        self.modules_list = full.modules_list
        self.shortcuts = full.shortcuts
        self.depth = depth

        self.reducers = nn.ModuleList(
            _build_cascaded_reducers(raw_channels, self.strides)
        )

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        residual = x
        for i, module in enumerate(self.modules_list):
            x = module(x)
            if i % 3 == 2:
                shortcut = self.shortcuts[str(i)](residual)
                if shortcut.shape[-1] != x.shape[-1]:
                    shortcut = F.adaptive_avg_pool1d(shortcut, x.shape[-1])
                x = F.relu(x + shortcut)
                residual = x
        outs: list[torch.Tensor] = []
        h = x
        for reducer in self.reducers:
            h = reducer(h)
            outs.append(h)
        return outs


if __name__ == "__main__":
    backbone = InceptionTime1DBackbone()
    x = torch.randn(2, 1, 16384)
    outs = backbone(x)
    print(f"InceptionTime1D pyramid: {[tuple(o.shape) for o in outs]}")
    print(f"strides={backbone.strides}  out_channels_per_level={backbone.out_channels_per_level}")
    n = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"params: {n:,}")
