"""ED-TCN 1D — Encoder-Decoder Temporal Convolutional Network.

Reference: Lea et al. (2017) "Temporal Convolutional Networks for
Action Segmentation and Detection".

Architecture (per `IMPLEMENTATION_PLAN.md` §4.1.c):
- Encoder: 3 blocks of (Conv1d(k=25, pad=12) + ReLU + MaxPool1d(k=2)).
  Channels 1 → 32 → 64 → 96.
- Decoder: 3 blocks of (Upsample(scale=2, nearest) + Conv1d(k=25) + ReLU).
  Symmetric channels: 96 → 64 → 32 → 32.
- No skip connections (original ED-TCN design).
- Head: Conv1d(32, num_classes, k=1).

The plan's "AcausalAttention" is interpreted as the standard non-causal
Conv1d (symmetric padding), which is the ED-TCN default — a plain
non-causal dilated conv achieves the same receptive field expansion.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EDTCN1D(nn.Module):
    """Encoder-decoder TCN with 3 levels of temporal pooling."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.num_classes = num_classes

        enc_channels = [32, 64, 96]
        dec_channels = [64, 32, 32]
        kernel = 25
        pad = kernel // 2

        # Encoder.
        enc_blocks = []
        in_ch = 1
        for out_ch in enc_channels:
            enc_blocks.append(nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=pad),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, stride=2),
            ))
            in_ch = out_ch
        self.encoder = nn.Sequential(*enc_blocks)

        # Decoder (no skip connections).
        dec_blocks = []
        in_ch = enc_channels[-1]
        for out_ch in dec_channels:
            dec_blocks.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=pad),
                nn.ReLU(inplace=True),
            ))
            in_ch = out_ch
        self.decoder = nn.Sequential(*dec_blocks)

        # Pixel-wise classifier.
        self.head = nn.Conv1d(dec_channels[-1], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        z = self.decoder(z)
        return self.head(z)
