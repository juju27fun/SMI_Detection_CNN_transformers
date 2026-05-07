"""1D Fully Convolutional Network backbone.

Based on Wang, Yan & Oates, "Time Series Classification from Scratch with Deep
Neural Networks: A Strong Baseline" (IJCNN 2017).

The original FCN preserves the temporal dimension entirely (stride 1
everywhere) and ends with a global average pool + linear classifier. As a
detection backbone we drop the GAP/classifier and expose a 3-level feature
pyramid at strides ``(8, 16, 32)``. To make the multi-scale head (FCOS)
actually useful, each level is produced by a **learned strided conv** rather
than a parameter-free average pool: the reducers are cascaded, so deeper
levels see a transformation of the shallower one and have their own
parameters. This turns FCN into a genuine hierarchical feature pyramid
from the reducer stack onward.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from detseg.models.backbones.base import Backbone1D


class FCN1DBackbone(Backbone1D):
    """3-block FCN feature extractor emitting a 3-level pyramid.

    Parameters
    ----------
    in_channels : int, default 1
    channels : tuple[int, int, int], default (128, 256, 128)
    kernel_sizes : tuple[int, int, int], default (8, 5, 3)
    strides : tuple[int, ...], default (8, 16, 32)
        Output strides for the pyramid levels.
    proj_channels : int, default 256
        Uniform channel count after the base-class projection.
    final_stride : int, optional
        Legacy single-stride knob. When provided, ``strides`` is overridden
        to ``(final_stride // 4, final_stride // 2, final_stride)`` so the
        deepest level matches the historical behaviour.
    """

    def __init__(
        self,
        in_channels: int = 1,
        channels: tuple = (128, 256, 128),
        kernel_sizes: tuple = (8, 5, 3),
        strides: tuple = (8, 16, 32),
        proj_channels: int = 256,
        final_stride: int | None = None,
    ) -> None:
        c1, c2, c3 = channels
        k1, k2, k3 = kernel_sizes

        if final_stride is not None:
            fs = int(final_stride)
            strides = (max(fs // 4, 1), max(fs // 2, 1), fs)

        super().__init__(
            feature_channels=tuple(c3 for _ in strides),
            strides=strides,
            proj_channels=proj_channels,
        )

        def block(cin: int, cout: int, k: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
            )

        self.block1 = block(in_channels, c1, k1)
        self.block2 = block(c1, c2, k2)
        self.block3 = block(c2, c3, k3)

        self.reducers = nn.ModuleList(_build_cascaded_reducers(c3, self.strides))

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        outs: list[torch.Tensor] = []
        h = x
        for reducer in self.reducers:
            h = reducer(h)
            outs.append(h)
        return outs


def _build_cascaded_reducers(channels: int, strides: tuple[int, ...]) -> list[nn.Module]:
    """Learned cascade of strided convs producing one feature map per stride.

    Each level downsamples by ``strides[i] / strides[i-1]`` relative to the
    previous one (``strides[0]`` relative to the input). Same channel count
    throughout — width changes belong to the base-class projection, not here.
    """
    reducers: list[nn.Module] = []
    prev = 1
    for s in strides:
        if s % prev != 0:
            raise ValueError(
                f"stride {s} is not a multiple of the previous level stride {prev}; "
                f"the cascade cannot honour it with integer factors"
            )
        ratio = s // prev
        if ratio == 1:
            reducers.append(nn.Identity())
        else:
            # kernel = 2r, stride = r, padding = r // 2 gives exactly the same
            # output length as AvgPool1d(kernel=r, stride=r) for any input L,
            # so swapping the old parameter-free pyramid for this learned one
            # is a drop-in replacement in terms of downstream tensor shapes.
            kernel = 2 * ratio
            padding = ratio // 2
            reducers.append(
                nn.Sequential(
                    nn.Conv1d(
                        channels, channels,
                        kernel_size=kernel, stride=ratio, padding=padding, bias=False,
                    ),
                    nn.BatchNorm1d(channels),
                    nn.ReLU(inplace=True),
                )
            )
        prev = s
    return reducers


if __name__ == "__main__":
    backbone = FCN1DBackbone()
    x = torch.randn(2, 1, 16384)
    outs = backbone(x)
    print(f"FCN1D pyramid: {[tuple(o.shape) for o in outs]}")
    print(f"strides={backbone.strides}  out_channels_per_level={backbone.out_channels_per_level}")
    n = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"params: {n:,}")
