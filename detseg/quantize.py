"""INT8 post-training quantisation for 1D detectors.

Two paths, in order of preference:

1. **PyTorch dynamic quantisation** (``torch.ao.quantization.quantize_dynamic``)
   — the simplest option, quantises ``Linear`` and ``LSTM`` layers to
   INT8 on CPU. Works out of the box for detectors whose heavy ops are
   Linear (DETR) but leaves ``Conv1d`` at FP32.

2. **ONNX Runtime static quantisation** — the right tool for CNN
   detectors (YOLO, FCOS). Export the model to ONNX, then call
   ``onnxruntime.quantization.quantize_dynamic`` (or static with a
   calibration dataset). Produces a proper INT8 .onnx file whose size
   and latency we can measure on the same footing for every model.

Both paths report a ``QuantReport`` with:
  - FP32 state-dict size on disk,
  - INT8 state-dict size on disk,
  - a callable ``predict_int8(signal) -> logits`` to score accuracy
    after quantisation.

For scoring-time usage, pair ``quantize_dynamic`` with an mAP loop:

    fp32_metrics = score_model(model, loader, ...)
    report = quantize_dynamic_pytorch(model, example_input=...)
    int8_metrics = score_model(report.quantised_model, loader, ...)
    delta_ap = fp32_metrics['mAP@0.5'] - int8_metrics['mAP@0.5']
"""

from __future__ import annotations

import io
import pathlib
from dataclasses import dataclass
from typing import Callable, Tuple

import torch
import torch.nn as nn


@dataclass
class QuantReport:
    """Summary of a post-training quantisation run."""

    method: str  # 'pytorch_dynamic' or 'onnx_dynamic'
    fp32_bytes: int
    int8_bytes: int
    quantised_model: nn.Module | None  # torch nn.Module, or None for ONNX path
    int8_onnx_path: pathlib.Path | None

    @property
    def size_ratio(self) -> float:
        return self.int8_bytes / max(self.fp32_bytes, 1)


def _state_dict_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def quantize_dynamic_pytorch(
    model: nn.Module,
    target_modules: Tuple[type, ...] = (nn.Linear,),
    dtype: torch.dtype = torch.qint8,
) -> QuantReport:
    """Apply PyTorch dynamic quantisation (Linear modules -> INT8, CPU only).

    This is the best option for transformers (DETR-1D, Swin-1D) where
    most compute is in ``nn.Linear``. For CNN detectors prefer the ONNX
    path (``quantize_to_onnx``), which also touches ``Conv1d``.
    """
    from torch.ao.quantization import quantize_dynamic

    fp32_bytes = _state_dict_bytes(model)
    quant_model = quantize_dynamic(
        model.cpu().train(False),
        qconfig_spec={cls: torch.ao.quantization.default_dynamic_qconfig for cls in target_modules},
        dtype=dtype,
    )
    int8_bytes = _state_dict_bytes(quant_model)
    return QuantReport(
        method="pytorch_dynamic",
        fp32_bytes=fp32_bytes,
        int8_bytes=int8_bytes,
        quantised_model=quant_model,
        int8_onnx_path=None,
    )


def quantize_to_onnx(
    model: nn.Module,
    example_input: torch.Tensor,
    fp32_onnx_path: str | pathlib.Path,
    int8_onnx_path: str | pathlib.Path,
    calibration_signals: list[torch.Tensor] | None = None,
    opset: int = 17,
) -> QuantReport:
    """Export the model to ONNX then apply static or dynamic INT8 quantisation.

    Static quantisation uses a small calibration set (pass
    ``calibration_signals`` as a list of ``(1, 1, L)`` tensors; at least
    10 representative samples is a good baseline). Dynamic quantisation
    (calibration_signals=None) is faster to set up but slightly less
    accurate on CNNs.

    The wrapped model's ``forward`` must accept the same shape as
    ``example_input`` — heads returning dicts are fine; ONNX handles
    structured outputs.
    """
    try:
        import onnxruntime  # noqa: F401
        from onnxruntime.quantization import quantize_dynamic as onnx_quantize_dynamic  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "quantize_to_onnx requires onnx + onnxruntime-tools. Install with "
            "`pip install onnx onnxruntime onnxruntime-tools`."
        ) from exc

    fp32_onnx_path = pathlib.Path(fp32_onnx_path)
    int8_onnx_path = pathlib.Path(int8_onnx_path)
    fp32_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.cpu().train(False)
    torch.onnx.export(
        model,
        example_input,
        fp32_onnx_path.as_posix(),
        opset_version=opset,
        input_names=["signal"],
        output_names=["out"],
        dynamic_axes={"signal": {0: "batch", 2: "length"}},
    )
    fp32_bytes = fp32_onnx_path.stat().st_size

    if calibration_signals is None:
        from onnxruntime.quantization import quantize_dynamic as _qd
        _qd(fp32_onnx_path.as_posix(), int8_onnx_path.as_posix())
    else:
        from onnxruntime.quantization import (
            CalibrationDataReader, QuantType,
        )
        from onnxruntime.quantization import quantize_static as _qs

        class _Reader(CalibrationDataReader):
            def __init__(self, signals: list[torch.Tensor]):
                self._iter = iter(
                    {"signal": s.numpy()} for s in signals
                )

            def get_next(self):
                try:
                    return next(self._iter)
                except StopIteration:
                    return None

        _qs(
            fp32_onnx_path.as_posix(),
            int8_onnx_path.as_posix(),
            _Reader(calibration_signals),
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
    int8_bytes = int8_onnx_path.stat().st_size

    return QuantReport(
        method="onnx_dynamic" if calibration_signals is None else "onnx_static",
        fp32_bytes=fp32_bytes,
        int8_bytes=int8_bytes,
        quantised_model=None,
        int8_onnx_path=int8_onnx_path,
    )


def compare_quantisation_map(
    model: nn.Module,
    quantised_model: nn.Module,
    score_fn: Callable[[nn.Module], list[list[tuple]]],
    ground_truths: list[list[tuple]],
    num_classes: int,
    iou_thresholds: Tuple[float, ...] = (0.3, 0.5, 0.7),
) -> dict:
    """Compute FP32 mAP, INT8 mAP and their difference (DeltaAP_quant).

    Parameters
    ----------
    model, quantised_model : nn.Module
    score_fn : callable
        Takes a model and returns the list of per-sample predictions
        (tuples). This is usually a lambda that closes over the test
        loader and the decode function.
    ground_truths : list of per-sample ``(cid, l, r)`` tuples
    num_classes : int
    iou_thresholds : tuple of float
    """
    from detseg.metrics.map1d import compute_map1d

    fp32_preds = score_fn(model)
    int8_preds = score_fn(quantised_model)
    fp32_map = compute_map1d(fp32_preds, ground_truths, num_classes, iou_thresholds)
    int8_map = compute_map1d(int8_preds, ground_truths, num_classes, iou_thresholds)
    out: dict[str, float] = {}
    for t in iou_thresholds:
        key = f"mAP@{t}"
        out[f"fp32_{key}"] = fp32_map[key]
        out[f"int8_{key}"] = int8_map[key]
        out[f"delta_{key}"] = fp32_map[key] - int8_map[key]
    return out
