"""Segmentation models for Phase 3.

Exports the 4 dense-segmentation architectures and a `build_segmenter`
factory mirroring `build_detector` in `detseg/models/detectors/detector.py`.
"""

from __future__ import annotations

import torch.nn as nn

from detseg.models.segmenters.ecg_delnet import ECGDelNet1D
from detseg.models.segmenters.ed_tcn import EDTCN1D
from detseg.models.segmenters.ms_tcn import MSTCN1D
from detseg.models.segmenters.phasenet import PhaseNet1D
from detseg.models.segmenters.transformer_segmenter import (
    PatchTSTSegmenter1D,
    SwinSegmenter1D,
)
from detseg.models.segmenters.scale_to_budget import scale_segmenter_to_budget

_SEGMENTER_FACTORIES = {
    "phasenet": PhaseNet1D,
    "ecg_delnet": ECGDelNet1D,
    "ed_tcn": EDTCN1D,
    "ms_tcn": MSTCN1D,
    "patchtst": PatchTSTSegmenter1D,
    "swin1d": SwinSegmenter1D,
    "swin": SwinSegmenter1D,
}


def build_segmenter(name: str, num_classes: int = 4, **kwargs) -> nn.Module:
    """Instantiate a segmentation model by name."""
    name = name.lower()
    if name not in _SEGMENTER_FACTORIES:
        raise ValueError(
            f"Unknown segmenter {name!r}. Available: {list(_SEGMENTER_FACTORIES)}"
        )
    return _SEGMENTER_FACTORIES[name](num_classes=num_classes, **kwargs)


__all__ = [
    "PhaseNet1D",
    "ECGDelNet1D",
    "EDTCN1D",
    "MSTCN1D",
    "PatchTSTSegmenter1D",
    "SwinSegmenter1D",
    "build_segmenter",
    "scale_segmenter_to_budget",
]
