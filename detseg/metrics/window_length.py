"""AP as a function of input window length.

Runs the detector at input lengths ``L_training * scale`` for each scale
in a list (typically ``(1, 2, 4)``), decoding with the backbone's native
stride. Since boxes are normalised (``cx_norm``, ``w_norm``), GT events
re-scale transparently — a GT at centre 0.3 stays at centre 0.3 at any
input length.

Usable only for fully-convolutional / position-independent detectors
(YOLO head, FCOS head, DETR with sinusoidal PE all qualify). Fixed-length
positional embeddings would need per-length re-interpolation to stay
valid.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch

from detseg.metrics.map1d import compute_map1d


def _scale_signal(signal: torch.Tensor, new_length: int) -> torch.Tensor:
    """Resample a ``(1, L)`` or ``(B, 1, L)`` signal to ``new_length``."""
    if signal.ndim == 2:
        signal = signal.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    out = torch.nn.functional.interpolate(
        signal, size=new_length, mode="linear", align_corners=False
    )
    if squeeze:
        out = out.squeeze(0)
    return out


def ap_vs_window_length(
    model: torch.nn.Module,
    signals: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    base_length: int,
    scales: Sequence[float] = (1.0, 2.0, 4.0),
    num_classes: int = 3,
    decode_fn: Callable | None = None,
    decode_kwargs: dict | None = None,
    iou_thresholds: Sequence[float] = (0.3, 0.5, 0.7),
    device: torch.device | str = "cpu",
) -> dict:
    """Compute mAP at each input window length.

    Parameters
    ----------
    model : nn.Module
        Detector whose ``forward`` returns either a Tensor (YOLO-style) or
        a dict (FCOS / DETR).
    signals : sequence of ``(1, base_length)`` tensors.
    targets : sequence of ``(K, 3)`` tensors — class, cx_norm, w_norm.
    base_length : int
    scales : sequence of float
    num_classes : int
    decode_fn : callable, optional
        If ``None``, uses the YOLO decoder. Signature varies by head.
    decode_kwargs : dict, optional
    iou_thresholds : sequence of float
    device : torch device or string
    """
    from detseg.metrics.decode import decode_predictions as _decode_yolo

    if decode_fn is None:
        decode_fn = _decode_yolo
    decode_kwargs = dict(decode_kwargs or {})
    decode_kwargs.setdefault("num_classes", num_classes)

    model = model.to(device)
    model.train(False)
    out: dict = {"scales": list(scales), "per_scale": []}

    with torch.no_grad():
        for scale in scales:
            new_length = int(round(base_length * scale))
            all_preds: list = []
            all_gts: list = []
            for sig, tgt in zip(signals, targets):
                sig_s = _scale_signal(sig.to(device), new_length).unsqueeze(0)
                logits = model(sig_s)
                stride = getattr(model, "stride", None)
                if decode_fn is _decode_yolo:
                    preds = decode_fn(
                        logits,
                        input_length=new_length,
                        stride=stride,
                        **decode_kwargs,
                    )
                else:
                    preds = decode_fn(
                        logits,
                        input_length=new_length,
                        **decode_kwargs,
                    )
                all_preds.extend(preds)
                if tgt.numel() == 0:
                    all_gts.append([])
                else:
                    rows = []
                    for r in tgt:
                        cid = int(r[0].item())
                        cn = float(r[1].item())
                        wn = float(r[2].item())
                        l = (cn - wn / 2) * new_length
                        rr = (cn + wn / 2) * new_length
                        rows.append((cid, l, rr))
                    all_gts.append(rows)
            m = compute_map1d(
                all_preds, all_gts, num_classes=num_classes, iou_thresholds=iou_thresholds
            )
            out["per_scale"].append(
                {
                    "scale": float(scale),
                    "input_length": new_length,
                    **{f"mAP@{t}": m[f"mAP@{t}"] for t in iou_thresholds},
                    "mAP_mean": m["mAP_mean"],
                    "n_samples": len(all_preds),
                    "n_gt": sum(len(g) for g in all_gts),
                }
            )
    return out
