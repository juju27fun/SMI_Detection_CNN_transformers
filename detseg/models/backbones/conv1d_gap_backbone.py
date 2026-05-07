"""1D Conv1D-GAP detection backbone — wrapper around `P0/models/conv1d_gap.py`.

Strips the GAP + fc1 + fc2 classifier head. The P0 Conv1DGAPClassifier
applies three Conv1D blocks each followed by ``MaxPool1d(kernel_size=2)`` so
the native stride after the conv stack is 8. That matches the finest
pyramid level directly; deeper levels (strides 16 and 32) are produced by
AvgPool1d reducers on the same feature map.
"""

from __future__ import annotations

import pathlib
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from detseg.models.backbones.base import Backbone1D

# Make P0 importable.
_P0 = pathlib.Path(__file__).resolve().parents[4] / "P0"
if str(_P0) not in sys.path:
    sys.path.insert(0, str(_P0))

from models.conv1d_gap import Conv1DGAPClassifier  # noqa: E402

_NATIVE_STRIDE = 8


class Conv1DGAPBackbone(Backbone1D):
    """Conv1D-GAP feature extractor emitting a 3-level pyramid.

    Parameters
    ----------
    width_mult : float, default 1.0
        Channel width multiplier.
    kernel_size : int, default 5
    dropout : float, default 0.2
    strides : tuple[int, ...], default (8, 16, 32)
        Must all be multiples of 8 (the native stride).
    proj_channels : int, default 256
    final_stride : int, optional
        Legacy single-stride knob.
    """

    def __init__(
        self,
        width_mult: float = 1.0,
        kernel_size: int = 5,
        dropout: float = 0.2,
        strides: tuple = (8, 16, 32),
        proj_channels: int = 256,
        final_stride: int | None = None,
    ) -> None:
        if final_stride is not None:
            fs = int(final_stride)
            strides = (max(fs // 4, 8), max(fs // 2, 8), fs)

        for s in strides:
            if s < _NATIVE_STRIDE or s % _NATIVE_STRIDE != 0:
                raise ValueError(
                    f"Every stride must be a positive multiple of {_NATIVE_STRIDE} "
                    f"(got {strides})."
                )

        full = Conv1DGAPClassifier(
            input_length=16384,
            num_classes=2,
            dropout=dropout,
            width_mult=width_mult,
            kernel_size=kernel_size,
        )
        raw_channels = full.conv3.out_channels

        super().__init__(
            feature_channels=tuple(raw_channels for _ in strides),
            strides=strides,
            proj_channels=proj_channels,
        )

        self.conv1 = full.conv1
        self.bn1 = full.bn1
        self.pool1 = full.pool1
        self.drop1 = full.drop1
        self.conv2 = full.conv2
        self.bn2 = full.bn2
        self.pool2 = full.pool2
        self.drop2 = full.drop2
        self.conv3 = full.conv3
        self.bn3 = full.bn3
        self.pool3 = full.pool3
        self.drop3 = full.drop3

        self.reducers = nn.ModuleList(
            [
                nn.AvgPool1d(kernel_size=s // _NATIVE_STRIDE, stride=s // _NATIVE_STRIDE)
                if s > _NATIVE_STRIDE
                else nn.Identity()
                for s in self.strides
            ]
        )

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.drop1(self.pool1(x))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.drop2(self.pool2(x))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.drop3(self.pool3(x))
        return [reducer(x) for reducer in self.reducers]


if __name__ == "__main__":
    backbone = Conv1DGAPBackbone()
    x = torch.randn(2, 1, 16384)
    outs = backbone(x)
    print(f"Conv1DGAP pyramid: {[tuple(o.shape) for o in outs]}")
    print(f"strides={backbone.strides}  out_channels_per_level={backbone.out_channels_per_level}")
    n = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"params: {n:,}")
