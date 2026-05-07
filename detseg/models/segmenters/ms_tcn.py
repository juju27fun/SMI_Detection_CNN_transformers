"""MS-TCN++ 1D — Multi-Stage Temporal Convolutional Network.

Reference: Li et al. (2020) "MS-TCN++: Multi-Stage Temporal
Convolutional Network for Action Segmentation".

Architecture (per `IMPLEMENTATION_PLAN.md` §4.1.d):
- DilatedResidualLayer(in, out, dilation) = Conv1d(k=3, dilation=d, pad=d)
  + ReLU + Conv1d(k=1) + Dropout, plus a residual skip.
- Stage block: stack of 10 dilated residual layers with dilations
  2^0 … 2^9, 64 channels, plus a final Conv1d(64, num_classes, k=1) projector.
- Full model: prediction-generation stage (takes the raw signal after a
  Conv1d(1, 64, k=1) projector) + 3 refinement stages (each takes the
  softmax of the previous stage's output). 4 stages total.
- No batch-norm (follows the original MS-TCN++ design). Dropout 0.5
  inside each residual layer.

`forward(x)`:
- Training mode: returns `list[Tensor]` with one (B, num_classes, L)
  logits tensor per stage.
- Eval mode: returns only the last stage as a single tensor.

`SegLoss` dispatches on the type so the training loop stays agnostic.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedResidualLayer(nn.Module):
    """Conv3 (dilated) + ReLU + Conv1 + Dropout, plus residual skip."""

    def __init__(self, dilation: int, in_channels: int, out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.conv_dilated = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=3, padding=dilation, dilation=dilation,
        )
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv_dilated(x))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return x + out


class SingleStageTCN(nn.Module):
    """One stage: 10 dilated residual layers + final num_classes projector."""

    def __init__(
        self,
        num_layers: int,
        num_classes: int,
        in_channels: int,
        hidden_channels: int = 64,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.conv_in = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)
        self.layers = nn.ModuleList([
            DilatedResidualLayer(
                dilation=2 ** i,
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                dropout=dropout,
            )
            for i in range(num_layers)
        ])
        self.conv_out = nn.Conv1d(hidden_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class MSTCN1D(nn.Module):
    """Multi-Stage TCN: 1 prediction-generation stage + 3 refinement stages."""

    def __init__(
        self,
        num_classes: int = 4,
        num_stages: int = 4,
        num_layers: int = 10,
        hidden_channels: int = 64,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_stages = num_stages

        # Prediction-generation stage takes the raw (1-channel) signal.
        self.stage1 = SingleStageTCN(
            num_layers=num_layers,
            num_classes=num_classes,
            in_channels=1,
            hidden_channels=hidden_channels,
            dropout=dropout,
        )
        # Refinement stages take (soft)max probabilities of the previous stage.
        self.refinement_stages = nn.ModuleList([
            SingleStageTCN(
                num_layers=num_layers,
                num_classes=num_classes,
                in_channels=num_classes,
                hidden_channels=hidden_channels,
                dropout=dropout,
            )
            for _ in range(num_stages - 1)
        ])

    def forward(self, x: torch.Tensor):
        out = self.stage1(x)
        outputs: List[torch.Tensor] = [out]
        for stage in self.refinement_stages:
            out = stage(F.softmax(out, dim=1))
            outputs.append(out)

        if self.training:
            return outputs
        return outputs[-1]
