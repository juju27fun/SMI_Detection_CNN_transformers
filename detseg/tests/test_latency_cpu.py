"""Regression test: latency benchmark runs on CPU and reports a sane device.

The convention (see ``AGENTS.md` and `.agents/skills/detseg-metrics/SKILL.md``) is that the
canonical bare key ``latency_median_ms`` is always measured on torch CPU,
single-thread, batch=1. ``benchmark_torch`` is the primitive used by both
``train_detection.py`` (single-point latency, via ``measure_inference_latency``)
and ``detseg.postprocess`` (multi-target latency). This test guards the
CPU path so a silent regression to GPU-only measurement is caught.
"""

from __future__ import annotations

import torch

from detseg.latency_bench import benchmark_torch
from detseg.models import build_detector


def test_benchmark_torch_cpu_runs_and_reports_device() -> None:
    model = build_detector("fcn1d", num_classes=3, head="yolo")
    report = benchmark_torch(
        model, batch_size=1, input_length=4096,
        device="cpu", n_warmup=3, n_iters=10,
    )
    assert report.target == "cpu"
    assert report.median_ms > 0.0
    assert report.p95_ms >= report.median_ms
    assert report.batch_size == 1
    assert report.input_length == 4096


def test_benchmark_torch_cpu_does_not_require_cuda() -> None:
    """Even on a CUDA-equipped host, the CPU path must not touch CUDA."""
    model = build_detector("fcn1d", num_classes=3, head="yolo")
    report = benchmark_torch(
        model, batch_size=1, input_length=4096,
        device="cpu", n_warmup=2, n_iters=5,
    )
    assert next(model.parameters()).device == torch.device("cpu")
    assert report.median_ms > 0.0
