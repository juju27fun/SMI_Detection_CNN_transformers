"""1D ResNet detection backbone — wrapper around `P0/models/resnet1d.py`.

Strips the GAP + feature_layer + classifier head and emits the **native**
3-level feature pyramid after ``layer2`` / ``layer3`` / ``layer4``:

Native strides from the P0 ResNet1D:
    stem conv (stride 2) * maxpool (stride 2)           = 4  after ``pool``
    * layer2 (stride 2)                                  = 8  after ``layer2``
    * layer3 (stride 2)                                  = 16 after ``layer3``
    * layer4 (stride 2)                                  = 32 after ``layer4``

So for L=16384 the pyramid has lengths (2048, 1024, 512) with channels
``(base_width*2, base_width*4, base_width*8)`` — a proper hierarchical
pyramid, unlike the flat-stride FCN/TCN/Inception backbones.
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

from models.resnet1d import ResNet1D  # noqa: E402


class ResNet1DBackbone(Backbone1D):
    """ResNet-18 style 1D feature extractor emitting a native 3-level pyramid.

    Parameters
    ----------
    base_width : int, default 64
        Width of the stem. Raw channel counts per pyramid level are
        ``(base_width*2, base_width*4, base_width*8)``.
    proj_channels : int, default 256
        Uniform channel count after projection.
    """

    def __init__(
        self,
        base_width: int = 64,
        kernel_size: int = 3,
        proj_channels: int = 256,
    ) -> None:
        raw_channels = (base_width * 2, base_width * 4, base_width * 8)
        super().__init__(
            feature_channels=raw_channels,
            strides=(8, 16, 32),
            proj_channels=proj_channels,
        )

        full = ResNet1D(
            input_length=16384,
            num_classes=2,
            base_width=base_width,
            kernel_size=kernel_size,
        )
        self.conv1 = full.conv1
        self.bn1 = full.bn1
        self.pool = full.pool
        self.layer1 = full.layer1
        self.layer2 = full.layer2
        self.layer3 = full.layer3
        self.layer4 = full.layer4

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.layer1(x)
        c8 = self.layer2(x)
        c16 = self.layer3(c8)
        c32 = self.layer4(c16)
        return [c8, c16, c32]


if __name__ == "__main__":
    backbone = ResNet1DBackbone(base_width=64)
    x = torch.randn(2, 1, 16384)
    outs = backbone(x)
    print(f"ResNet1D pyramid: {[tuple(o.shape) for o in outs]}")
    print(f"strides={backbone.strides}  out_channels_per_level={backbone.out_channels_per_level}")
    n = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"params: {n:,}")
