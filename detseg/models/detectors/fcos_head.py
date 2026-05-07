"""1D FCOS detection head (anchor-free, dense, multi-scale).

FCOS (Tian et al. 2019) adapted to 1D intervals. At each point of each
pyramid level the head predicts:

- ``num_classes`` classification logits (per-class sigmoid),
- 2 regression targets ``(l, r)``: distance to the left / right endpoints
  of the event interval in input samples (both non-negative),
- a single centerness logit, trained to regress
  ``sqrt(min(l, r) / max(l, r))`` (high near event centers).

Towers (4 conv-GN-ReLU blocks) are **shared across levels**, while per-level
learnable scale factors on the regression pre-exponential stabilise training
(standard FCOS trick — without it the head has to accommodate the stride
jump between levels).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FCOS1DHead(nn.Module):
    """Shared-tower FCOS head over a 1D feature pyramid.

    Parameters
    ----------
    in_channels : int
        Channel count of each pyramid level (must be uniform — enforced by
        the ``Backbone1D`` contract).
    num_classes : int
    num_levels : int
        Number of pyramid levels (length of backbone.strides).
    num_convs : int, default 4
        Depth of the classification / regression towers.
    hidden_channels : int, default 256
    prior_prob : float, default 0.01
        Classification bias init so foreground probability starts low.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_levels: int,
        num_convs: int = 4,
        hidden_channels: int = 256,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_levels = num_levels

        def tower() -> nn.Sequential:
            layers: list[nn.Module] = []
            cin = in_channels
            for _ in range(num_convs):
                layers.append(nn.Conv1d(cin, hidden_channels, kernel_size=3, padding=1, bias=False))
                layers.append(nn.GroupNorm(8, hidden_channels))
                layers.append(nn.ReLU(inplace=True))
                cin = hidden_channels
            return nn.Sequential(*layers)

        self.cls_tower = tower()
        self.reg_tower = tower()

        self.cls_logits = nn.Conv1d(hidden_channels, num_classes, kernel_size=3, padding=1)
        self.bbox_pred = nn.Conv1d(hidden_channels, 2, kernel_size=3, padding=1)
        self.centerness = nn.Conv1d(hidden_channels, 1, kernel_size=3, padding=1)

        # Per-level learnable scale on the regression pre-exponential.
        self.scales = nn.Parameter(torch.ones(num_levels))

        # Init: classification bias for low foreground prior.
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_value)
        # Regression bias small so we start near exp(0) = 1 sample distance
        # (scaled per-level by stride downstream when computing loss / decode).
        nn.init.constant_(self.bbox_pred.bias, 0.0)
        nn.init.constant_(self.centerness.bias, 0.0)

    def forward(self, feats: list[torch.Tensor]) -> dict[str, list[torch.Tensor]]:
        if len(feats) != self.num_levels:
            raise RuntimeError(
                f"FCOS1DHead expected {self.num_levels} levels, got {len(feats)}"
            )
        cls_out: list[torch.Tensor] = []
        reg_out: list[torch.Tensor] = []
        ctr_out: list[torch.Tensor] = []
        for i, f in enumerate(feats):
            cls_feat = self.cls_tower(f)
            reg_feat = self.reg_tower(f)
            cls_out.append(self.cls_logits(cls_feat))
            # Per-level scale + exp so regressed distances are positive.
            reg = torch.exp(self.bbox_pred(reg_feat) * self.scales[i])
            reg_out.append(reg)
            ctr_out.append(self.centerness(cls_feat))
        return {"cls_logits": cls_out, "bbox_preds": reg_out, "centernesses": ctr_out}
