"""1D Temporal Convolutional Network (TCN) backbone.

Non-causal variant inspired by Bai, Kolter & Koltun, "An Empirical Evaluation
of Generic Convolutional and Recurrent Networks for Sequence Modeling" (2018),
adapted to detection: lengths are preserved by symmetric padding (no causal
shift), and the backbone emits a 3-level feature pyramid at strides
``(8, 16, 32)``.

Each block:
    Conv1d(k, dilation=d, padding=(k-1)*d/2) - BN - ReLU - Dropout
    Conv1d(k, dilation=d, padding=(k-1)*d/2) - BN - ReLU - Dropout
    + residual (1x1 conv if channel mismatch)

The receptive field doubles per block via dilation = 2^i. With ``depth=8`` and
``kernel_size=3``, RF ~= 1 + 2*(k-1)*(2^depth - 1) = 1 + 4*255 = 1021 samples,
plenty for events of width ~50-150.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from detseg.models.backbones.base import Backbone1D
from detseg.models.backbones.fcn1d import _build_cascaded_reducers


class _TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.drop(self.relu(self.bn2(self.conv2(out))))
        if out.shape[-1] != identity.shape[-1]:
            identity = identity[..., : out.shape[-1]]
        return self.relu(out + identity)


class TCN1DBackbone(Backbone1D):
    """Stacked dilated TCN feature extractor emitting a 3-level pyramid.

    Parameters
    ----------
    in_channels : int, default 1
    channels : tuple[int, ...], default (64, 64, 64, 96, 96, 128, 128, 128)
        Per-block output channels (length = depth).
    kernel_size : int, default 3
    dropout : float, default 0.1
    strides : tuple[int, ...], default (8, 16, 32)
        Output strides for the pyramid levels. The TCN is stride-preserving,
        so each level is produced by a cascade of **learned strided convs**
        applied to the deepest block output; each level has its own
        parameters (no more shared AvgPool features).
    proj_channels : int, default 256
    final_stride : int, optional
        Legacy single-stride knob mapping to ``(final_stride // 4,
        final_stride // 2, final_stride)``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        channels: tuple = (64, 64, 64, 96, 96, 128, 128, 128),
        kernel_size: int = 3,
        dropout: float = 0.1,
        strides: tuple = (8, 16, 32),
        proj_channels: int = 256,
        final_stride: int | None = None,
    ) -> None:
        if final_stride is not None:
            fs = int(final_stride)
            strides = (max(fs // 4, 1), max(fs // 2, 1), fs)

        super().__init__(
            feature_channels=tuple(channels[-1] for _ in strides),
            strides=strides,
            proj_channels=proj_channels,
        )

        blocks = []
        prev = in_channels
        for i, ch in enumerate(channels):
            dilation = 2 ** i
            blocks.append(_TCNBlock(prev, ch, kernel_size, dilation, dropout))
            prev = ch
        self.blocks = nn.Sequential(*blocks)

        self.reducers = nn.ModuleList(
            _build_cascaded_reducers(channels[-1], self.strides)
        )

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.blocks(x)
        outs: list[torch.Tensor] = []
        h = x
        for reducer in self.reducers:
            h = reducer(h)
            outs.append(h)
        return outs


if __name__ == "__main__":
    backbone = TCN1DBackbone()
    x = torch.randn(2, 1, 16384)
    outs = backbone(x)
    print(f"TCN1D pyramid: {[tuple(o.shape) for o in outs]}")
    print(f"strides={backbone.strides}  out_channels_per_level={backbone.out_channels_per_level}")
    n = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"params: {n:,}")
