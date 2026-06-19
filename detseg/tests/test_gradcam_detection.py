from __future__ import annotations

import torch

from detseg.gradcam_detection import GradCAM1D
from detseg.models import build_detector


def _target_class0_at_center(out):
    idx = out.shape[-1] // 2
    return out[0, 0, idx] + out[0, 1, idx], None, {"target_index": idx}


def test_gradcam_yolo_returns_input_length_heatmap_for_fcn():
    model = build_detector("fcn1d", num_classes=3, head="yolo", final_stride=32)
    model.eval()
    cam = GradCAM1D(model)
    try:
        x = torch.randn(1, 1, 512)
        heatmap, meta = cam.compute(x, _target_class0_at_center, None, input_length=512)
    finally:
        cam.close()

    assert heatmap.shape == (512,)
    assert heatmap.dtype.kind == "f"
    assert meta["level"] == 2
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0


def test_gradcam_smoke_requested_yolo_backbones():
    backbones = ["fcn1d", "conv1d_gap", "convnext1d", "swin1d", "patchtst"]
    for name in backbones:
        kwargs = {"final_stride": 32} if name in {"fcn1d", "conv1d_gap"} else {}
        model = build_detector(name, num_classes=3, head="yolo", **kwargs)
        model.eval()
        cam = GradCAM1D(model)
        try:
            x = torch.randn(1, 1, 512)
            heatmap, _meta = cam.compute(x, _target_class0_at_center, None, input_length=512)
        finally:
            cam.close()
        assert heatmap.shape == (512,), name
        assert torch.isfinite(torch.from_numpy(heatmap)).all(), name
