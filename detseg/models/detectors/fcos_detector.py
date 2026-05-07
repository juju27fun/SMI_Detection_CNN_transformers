"""FCOS-1D detector: multi-scale backbone + optional FPN + FCOS head."""

from __future__ import annotations

import torch
import torch.nn as nn

from detseg.models.backbones import Backbone1D
from detseg.models.detectors.fcos_head import FCOS1DHead
from detseg.models.detectors.fpn1d import FPN1D


class FCOSDetector1D(nn.Module):
    """Assemble a FCOS-1D detector on top of a ``Backbone1D``.

    Parameters
    ----------
    backbone : Backbone1D
        Must emit the standard multi-scale pyramid (list of ``num_levels``
        tensors with uniform ``proj_channels``).
    num_classes : int
    use_fpn : bool, default True
        Add a lightweight top-down FPN-1D between the backbone and the head.
        The base-class projection already unifies channels, so the FPN's role
        here is purely the top-down information flow.
    head_hidden : int, default 256
        Width of the FCOS tower convs.
    num_convs : int, default 4
    """

    def __init__(
        self,
        backbone: Backbone1D,
        num_classes: int,
        use_fpn: bool = True,
        head_hidden: int = 256,
        num_convs: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.strides = backbone.strides
        self.use_fpn = use_fpn
        in_channels = backbone.out_channels_per_level[-1]
        if use_fpn:
            self.fpn = FPN1D(
                in_channels_per_level=backbone.out_channels_per_level,
                out_channels=in_channels,
            )
        else:
            self.fpn = None
        self.head = FCOS1DHead(
            in_channels=in_channels,
            num_classes=num_classes,
            num_levels=backbone.num_levels,
            num_convs=num_convs,
            hidden_channels=head_hidden,
        )

    def forward(self, x: torch.Tensor) -> dict:
        feats = self.backbone(x)
        if self.fpn is not None:
            feats = self.fpn(feats)
        return self.head(feats)
