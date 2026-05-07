"""Cross-target inference latency + throughput benchmark.

Measures detector latency (median + p95) and throughput (samples/s) on a
range of deployment targets:

- ``cpu``       : local desktop CPU. PyTorch forward pass, single batch.
- ``cuda``      : local GPU if available (for completeness; the paper's
  embedded story does not live here).
- ``onnx_cpu``  : ONNX Runtime CPU provider. Closest proxy for a Jetson
  Nano CPU deployment since ORT is the runtime most embedded targets use.
- ``jetson``    : ONNX Runtime CUDA provider on a host with a compatible
  GPU, as a Jetson proxy.

We do NOT attempt to cross-compile for Cortex-M here — that requires
TFLite Micro and usually runs on the target device itself. For Cortex-M
the workflow is: export an INT8 .onnx via ``quantize.quantize_to_onnx``,
convert it to TFLite, then run the TFLite Micro benchmark on the board.

The function ``scaling_benchmark`` sweeps a list of input lengths
(e.g. 4 K / 8 K / 16 K / 32 K) so the transformer's quadratic attention
regime is visible on the plot.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn


@dataclass
class LatencyReport:
    target: str
    batch_size: int
    input_length: int
    median_ms: float
    p95_ms: float
    throughput_samples_per_s: float
    raw: list[float] = field(default_factory=list)


def _pct(values: Sequence[float], p: float) -> float:
    """Percentile with linear interpolation (numpy default 'linear').

    Kept as a thin wrapper so the benchmark report stays a plain Python
    list; avoids biasing the p95 on small N by an index-round-only scheme.
    """
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def _torch_forward(
    model: nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
) -> Callable[[], None]:
    model = model.to(device).train(False)
    inputs = inputs.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()

    def _fwd() -> None:
        with torch.no_grad():
            _ = model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()

    return _fwd


def benchmark_torch(
    model: nn.Module,
    batch_size: int,
    input_length: int,
    device: str = "cpu",
    n_warmup: int = 20,
    n_iters: int = 200,
) -> LatencyReport:
    dev = torch.device(device)
    inputs = torch.randn(batch_size, 1, input_length, device=dev)
    fwd = _torch_forward(model, inputs, dev)
    for _ in range(n_warmup):
        fwd()
    times: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fwd()
        times.append((time.perf_counter() - t0) * 1000.0)
    median = statistics.median(times)
    p95 = _pct(times, 95.0)
    tp = batch_size / (median / 1000.0) if median > 0 else 0.0
    return LatencyReport(
        target=device,
        batch_size=batch_size,
        input_length=input_length,
        median_ms=median,
        p95_ms=p95,
        throughput_samples_per_s=tp,
        raw=times,
    )


def benchmark_onnx(
    onnx_path: str,
    batch_size: int,
    input_length: int,
    providers: Sequence[str] = ("CPUExecutionProvider",),
    n_warmup: int = 20,
    n_iters: int = 200,
) -> LatencyReport:
    """Benchmark an ONNX model via ONNX Runtime."""
    import numpy as np

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "benchmark_onnx requires onnxruntime. Install with `pip install onnxruntime`."
        ) from exc

    sess = ort.InferenceSession(onnx_path, providers=list(providers))
    name = sess.get_inputs()[0].name
    dummy = np.random.randn(batch_size, 1, input_length).astype(np.float32)
    for _ in range(n_warmup):
        sess.run(None, {name: dummy})
    times: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        sess.run(None, {name: dummy})
        times.append((time.perf_counter() - t0) * 1000.0)
    median = statistics.median(times)
    p95 = _pct(times, 95.0)
    tp = batch_size / (median / 1000.0) if median > 0 else 0.0
    return LatencyReport(
        target="_".join(providers),
        batch_size=batch_size,
        input_length=input_length,
        median_ms=median,
        p95_ms=p95,
        throughput_samples_per_s=tp,
        raw=times,
    )


def scaling_benchmark(
    model: nn.Module,
    input_lengths: Sequence[int] = (4096, 8192, 16384, 32768),
    batch_size: int = 1,
    device: str = "cpu",
    n_iters: int = 100,
) -> dict:
    """Run ``benchmark_torch`` across multiple input lengths.

    Central to the transformer embeddability story: makes the quadratic
    attention regime visible on a plot of latency / memory vs L.
    """
    reports: list[dict] = []
    for L in input_lengths:
        try:
            r = benchmark_torch(
                model,
                batch_size=batch_size,
                input_length=L,
                device=device,
                n_iters=n_iters,
            )
            reports.append(
                {
                    "input_length": L,
                    "median_ms": r.median_ms,
                    "p95_ms": r.p95_ms,
                    "throughput": r.throughput_samples_per_s,
                }
            )
        except Exception as exc:
            reports.append({"input_length": L, "error": str(exc)})
    return {"batch_size": batch_size, "device": device, "reports": reports}
