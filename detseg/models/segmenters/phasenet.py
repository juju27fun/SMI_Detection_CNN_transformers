"""PhaseNet 1D — symmetric U-Net for dense segmentation.

Reference: Zhu & Beroza (2019) "PhaseNet: a deep-neural-network-based
seismic arrival-time picking method".

Architecture (per `IMPLEMENTATION_PLAN.md` §4.1.a):
- Encoder: 4 stages × (Conv1d(k=7) + BN + ReLU + MaxPool(k=4)),
  channels 1 → 8 → 16 → 32 → 64.
- Bottleneck: Conv1d(64, 128, k=7) + BN + ReLU at length L/256.
- Decoder: 4 stages × (ConvTranspose1d(k=4, stride=4) + concat skip
  + Conv1d(k=7) + BN + ReLU), channels symmetric to the encoder.
- Head: Conv1d(8, num_classes, k=1).

`forward(x)` returns logits of shape (B, num_classes, L).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv_bn_relu(in_ch: int, out_ch: int, kernel_size: int = 7) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(inplace=True),
    )


class PhaseNet1D(nn.Module):
    """1D U-Net (PhaseNet flavour) with 4 encoder/decoder stages."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.num_classes = num_classes

        # Encoder: 4 stages, channels 1 -> 8 -> 16 -> 32 -> 64.
        self.enc1 = _conv_bn_relu(1, 8)
        self.enc2 = _conv_bn_relu(8, 16)
        self.enc3 = _conv_bn_relu(16, 32)
        self.enc4 = _conv_bn_relu(32, 64)
        self.pool = nn.MaxPool1d(kernel_size=4, stride=4)

        # Bottleneck.
        self.bottleneck = _conv_bn_relu(64, 128)

        # Decoder: ConvTranspose1d (k=4, stride=4) + concat skip + Conv block.
        self.up4 = nn.ConvTranspose1d(128, 64, kernel_size=4, stride=4)
        self.dec4 = _conv_bn_relu(128, 64)  # 64 (skip) + 64 (up)

        self.up3 = nn.ConvTranspose1d(64, 32, kernel_size=4, stride=4)
        self.dec3 = _conv_bn_relu(64, 32)   # 32 (skip) + 32 (up)

        self.up2 = nn.ConvTranspose1d(32, 16, kernel_size=4, stride=4)
        self.dec2 = _conv_bn_relu(32, 16)   # 16 (skip) + 16 (up)

        self.up1 = nn.ConvTranspose1d(16, 8, kernel_size=4, stride=4)
        self.dec1 = _conv_bn_relu(16, 8)    # 8 (skip) + 8 (up)

        # Pixel-wise classifier.
        self.head = nn.Conv1d(8, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)              # (B, 8, L)
        s2 = self.enc2(self.pool(s1))  # (B, 16, L/4)
        s3 = self.enc3(self.pool(s2))  # (B, 32, L/16)
        s4 = self.enc4(self.pool(s3))  # (B, 64, L/64)

        b = self.bottleneck(self.pool(s4))  # (B, 128, L/256)

        d4 = self.up4(b)                          # (B, 64, L/64)
        d4 = self.dec4(torch.cat([d4, s4], dim=1))

        d3 = self.up3(d4)                         # (B, 32, L/16)
        d3 = self.dec3(torch.cat([d3, s3], dim=1))

        d2 = self.up2(d3)                         # (B, 16, L/4)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))

        d1 = self.up1(d2)                         # (B, 8, L)
        d1 = self.dec1(torch.cat([d1, s1], dim=1))

        return self.head(d1)                      # (B, num_classes, L)
