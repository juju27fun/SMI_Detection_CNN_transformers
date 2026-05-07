"""Regression test: ``postprocess.measure_latency_targets`` writes the ONNX-CPU key.

The convention key ``embed/latency_median_ms_onnx_cpu`` is the canonical
embedded-deployment proxy. ONNX Runtime is an optional dependency, so the
test skips when it is missing rather than failing the suite. When ORT is
present, the test guarantees the key is populated (and prefixed with
``embed/`` per metrics-conventions.md).
"""

from __future__ import annotations

import pytest

from detseg.models import build_detector


def test_measure_latency_targets_writes_onnx_cpu_key() -> None:
    pytest.importorskip("onnxruntime")
    from detseg.postprocess import measure_latency_targets

    model = build_detector("fcn1d", num_classes=3, head="yolo")
    out = measure_latency_targets(
        model, input_length=4096, n_warmup=2, n_iters=5,
    )
    assert "embed/latency_median_ms_cpu" in out
    assert out["embed/latency_median_ms_cpu"] > 0.0
    assert "embed/latency_median_ms_onnx_cpu" in out
    assert out["embed/latency_median_ms_onnx_cpu"] > 0.0


def test_measure_latency_targets_uses_embed_prefix() -> None:
    """No legacy bare keys should leak through."""
    from detseg.postprocess import measure_latency_targets

    model = build_detector("fcn1d", num_classes=3, head="yolo")
    out = measure_latency_targets(
        model, input_length=4096, n_warmup=2, n_iters=5,
    )
    assert "latency_median_ms_cpu" not in out
    assert "latency_median_ms_cuda" not in out
    assert "latency_median_ms_onnx_cpu" not in out
    for k in out:
        assert k.startswith("embed/"), f"unexpected key prefix: {k}"
