"""ECG-DelNet 1D — configurable U-Net for dense segmentation.

Reference: Jimenez-Perez et al. (2021) "Delineation of the
electrocardiogram with a mixed-quality-annotations dataset using CNNs".

Architecture (per `IMPLEMENTATION_PLAN.md` §4.1.b):
- Encoder: `depth` stages × (Conv1d(k=9) + BN + ReLU + MaxPool(k=2)),
  channels 1 → base_width → 2*base_width → … (width doubles per stage).
- Bottleneck: Conv1d doubling the width again.
- Decoder: `depth` stages with ConvTranspose1d(k=2, stride=2) + concat
  skip + Conv1d(k=9) + BN + ReLU.
- Head: Conv1d(base_width, num_classes, k=1).

Configurable via `depth` (2-5) and `base_width` (8-64). Defaults:
depth=4, base_width=16, kernel_size=9.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv_bn_relu(in_ch: int, out_ch: int, kernel_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(inplace=True),
    )


class ECGDelNet1D(nn.Module):
    """Configurable 1D U-Net with MaxPool(k=2) and kernel-9 convolutions."""

    def __init__(
        self,
        num_classes: int = 4,
        depth: int = 4,
        base_width: int = 16,
        kernel_size: int = 9,
    ):
        super().__init__()
        if depth < 2 or depth > 5:
            raise ValueError(f"depth must be in [2, 5], got {depth}")
        if base_width < 4:
            raise ValueError(f"base_width must be >= 4, got {base_width}")

        self.num_classes = num_classes
        self.depth = depth
        self.base_width = base_width

        # Encoder.
        widths = [base_width * (2 ** i) for i in range(depth)]
        self.encoders = nn.ModuleList()
        in_ch = 1
        for w in widths:
            self.encoders.append(_conv_bn_relu(in_ch, w, kernel_size))
            in_ch = w
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # Bottleneck (doubles the deepest width).
        bottleneck_width = widths[-1] * 2
        self.bottleneck = _conv_bn_relu(widths[-1], bottleneck_width, kernel_size)

        # Decoder (symmetric to encoder).
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        prev = bottleneck_width
        for w in reversed(widths):
            self.ups.append(nn.ConvTranspose1d(prev, w, kernel_size=2, stride=2))
            # After concat with the matching skip (w channels) we get 2*w.
            self.decoders.append(_conv_bn_relu(w * 2, w, kernel_size))
            prev = w

        # Head.
        self.head = nn.Conv1d(base_width, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        out = x
        for enc in self.encoders:
            out = enc(out)
            skips.append(out)
            out = self.pool(out)

        out = self.bottleneck(out)

        # Walk decoders in reverse order of the skip connections.
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            out = up(out)
            out = dec(torch.cat([out, skip], dim=1))

        return self.head(out)
