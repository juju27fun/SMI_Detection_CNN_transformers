"""1D detection factory.

Two heads are supported on top of any ``Backbone1D`` backbone:

- ``head="yolo"`` (default, backward-compatible): single-scale YOLO-1D head
  consuming only the coarsest pyramid level. Returns a Tensor
  ``(B, 1+nc+2, L')``.
- ``head="fcos"``: multi-scale FCOS-1D head with optional FPN-1D. Returns a
  dict of per-level tensors (cls_logits, bbox_preds, centernesses).

Use ``build_detector(name, ...)`` for YOLO runs and ``build_fcos_detector(name, ...)``
for FCOS runs, or pick via ``build_detector(name, head="fcos")``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from detseg.models.backbones import (
    Conv1DGAPBackbone,
    ConvNeXt1DBackbone,
    FCN1DBackbone,
    InceptionTime1DBackbone,
    MomentOfficialBackbone1D,
    PatchTST1DBackbone,
    PatchTSTPretrained1DBackbone,
    ResNet1DBackbone,
    Swin1DBackbone,
    TCN1DBackbone,
)
from detseg.models.detectors.detr1d import DETR1D
from detseg.models.detectors.fcos_detector import FCOSDetector1D
from detseg.models.detectors.yolo_head import YoloHead1D


class Detector1D(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int):
        super().__init__()
        if not hasattr(backbone, "out_channels") or not hasattr(backbone, "stride"):
            raise AttributeError("Backbone must expose .out_channels and .stride")
        self.backbone = backbone
        self.num_classes = num_classes
        self.head = YoloHead1D(in_channels=backbone.out_channels, num_classes=num_classes)
        self.stride = backbone.stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


_BACKBONE_FACTORIES = {
    "fcn1d": FCN1DBackbone,
    "resnet1d": ResNet1DBackbone,
    "inception1d": InceptionTime1DBackbone,
    "tcn1d": TCN1DBackbone,
    "conv1d_gap": Conv1DGAPBackbone,
    "swin1d": Swin1DBackbone,
    "convnext1d": ConvNeXt1DBackbone,
    "patchtst": PatchTST1DBackbone,
    "patchtst_pretrained": PatchTSTPretrained1DBackbone,
    "moment_official": MomentOfficialBackbone1D,
}


def build_detector(
    name: str,
    num_classes: int = 3,
    head: str = "yolo",
    use_fpn: bool = True,
    num_queries: int = 30,
    backbone_instance: nn.Module | None = None,
    **backbone_kwargs,
) -> nn.Module:
    """Build a 1D detector.

    Parameters
    ----------
    name : str
        Backbone name (``fcn1d``, ``resnet1d``, ``inception1d``, ``tcn1d``,
        ``conv1d_gap``).
    num_classes : int
    head : {"yolo", "fcos", "detr"}, default "yolo"
        Detection head family. ``yolo`` keeps the legacy single-scale
        ``YoloHead1D``; ``fcos`` uses the multi-scale FCOS-1D head on the
        full pyramid; ``detr`` wraps the backbone in a DETR-1D transformer
        encoder-decoder with set prediction (no NMS).
    use_fpn : bool, default True
        Only relevant for ``head="fcos"``. Adds a lightweight top-down
        FPN-1D between backbone and head.
    num_queries : int, default 30
        Only relevant for ``head="detr"``. Number of learned object queries.
    backbone_instance : nn.Module, optional
        Pre-built backbone. When provided, ``name`` is only used for error
        messages and ``backbone_kwargs`` are ignored. Use this to plug in a
        parameter-budget-scaled backbone from ``scale_to_budget``.
    **backbone_kwargs :
        Passed through to the backbone factory (e.g. ``final_stride``,
        ``base_width``, ``channels``).
    """
    name = name.lower()
    if name not in _BACKBONE_FACTORIES:
        raise ValueError(f"Unknown backbone {name!r}. Available: {list(_BACKBONE_FACTORIES)}")
    if backbone_instance is not None:
        if backbone_kwargs:
            raise ValueError(
                "build_detector: pass either backbone_instance or backbone_kwargs, not both"
            )
        backbone = backbone_instance
    else:
        backbone = _BACKBONE_FACTORIES[name](**backbone_kwargs)
    head = head.lower()
    if head == "yolo":
        return Detector1D(backbone, num_classes=num_classes)
    if head == "fcos":
        return FCOSDetector1D(backbone, num_classes=num_classes, use_fpn=use_fpn)
    if head == "detr":
        return DETR1D(backbone, num_classes=num_classes, num_queries=num_queries)
    raise ValueError(f"Unknown head {head!r}. Supported: 'yolo', 'fcos', 'detr'.")
