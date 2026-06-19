"""Scale segmentation models to a target parameter budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch.nn as nn

from detseg.models.segmenters.ecg_delnet import ECGDelNet1D
from detseg.models.segmenters.ed_tcn import EDTCN1D
from detseg.models.segmenters.ms_tcn import MSTCN1D
from detseg.models.segmenters.phasenet import PhaseNet1D
from detseg.models.segmenters.transformer_segmenter import (
    PatchTSTSegmenter1D,
    SwinSegmenter1D,
)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class _Knob:
    name: str
    default: float
    min_value: float
    max_value: float
    to_kwargs: Callable[[float], dict] | None = None


def _round_multiple(value: float, multiple: int, minimum: int) -> int:
    return max(int(round(value / multiple) * multiple), minimum)


def _ecg_width(w: float) -> dict:
    return {"base_width": _round_multiple(w, 4, 4)}


def _mstcn_width(w: float) -> dict:
    return {"hidden_channels": _round_multiple(w, 8, 16)}


def _patchtst_width(w: float) -> dict:
    return {"embed_dim": _round_multiple(w, 8, 16)}


def _swin_width(w: float) -> dict:
    return {"embed_dim": _round_multiple(w, 8, 16)}


def _phasenet_width(_w: float) -> dict:
    return {}


def _ed_tcn_width(_w: float) -> dict:
    return {}


_KNOBS: dict[str, tuple[type[nn.Module], _Knob]] = {
    "phasenet": (
        PhaseNet1D,
        _Knob("fixed", default=1, min_value=1, max_value=1, to_kwargs=_phasenet_width),
    ),
    "ecg_delnet": (
        ECGDelNet1D,
        _Knob("base_width", default=16, min_value=4, max_value=128, to_kwargs=_ecg_width),
    ),
    "ed_tcn": (
        EDTCN1D,
        _Knob("fixed", default=1, min_value=1, max_value=1, to_kwargs=_ed_tcn_width),
    ),
    "ms_tcn": (
        MSTCN1D,
        _Knob("hidden_channels", default=64, min_value=16, max_value=256, to_kwargs=_mstcn_width),
    ),
    "patchtst": (
        PatchTSTSegmenter1D,
        _Knob("embed_dim", default=128, min_value=16, max_value=512, to_kwargs=_patchtst_width),
    ),
    "swin1d": (
        SwinSegmenter1D,
        _Knob("embed_dim", default=64, min_value=16, max_value=256, to_kwargs=_swin_width),
    ),
    "swin": (
        SwinSegmenter1D,
        _Knob("embed_dim", default=64, min_value=16, max_value=256, to_kwargs=_swin_width),
    ),
}


def _instantiate(cls: type[nn.Module], knob: _Knob, value: float, kwargs: dict) -> nn.Module:
    build_kwargs = dict(kwargs)
    if knob.to_kwargs is not None:
        build_kwargs.update(knob.to_kwargs(value))
    else:
        build_kwargs[knob.name] = value
    return cls(**build_kwargs)


def scale_segmenter_to_budget(
    name: str,
    target_params: int,
    tolerance: float = 0.2,
    max_iters: int = 25,
    extra_kwargs: dict | None = None,
) -> tuple[nn.Module, dict]:
    """Build a segmenter with trainable params close to ``target_params``.

    Fixed-shape models are returned unchanged with ``converged=False`` unless
    their default parameter count already falls within tolerance.
    """
    name = name.lower()
    extra_kwargs = dict(extra_kwargs or {})
    if name not in _KNOBS:
        raise ValueError(f"unknown segmenter {name!r}; available: {list(_KNOBS)}")
    cls, knob = _KNOBS[name]

    if knob.min_value == knob.max_value:
        model = _instantiate(cls, knob, knob.default, extra_kwargs)
        params = _count_params(model)
        converged = abs(params - target_params) / max(target_params, 1) <= tolerance
        return model, {
            "params": params,
            "knob_name": knob.name,
            "knob_value": knob.default,
            "iters": 1,
            "target": target_params,
            "tolerance": tolerance,
            "converged": converged,
        }

    lo, hi = knob.min_value, knob.max_value
    best: tuple[float, nn.Module, int] | None = None
    for i in range(max_iters):
        mid = (lo + hi) / 2.0
        try:
            model = _instantiate(cls, knob, mid, extra_kwargs)
        except Exception:
            hi = mid
            continue
        params = _count_params(model)
        if best is None or abs(params - target_params) < abs(best[2] - target_params):
            best = (mid, model, params)
        if abs(params - target_params) / max(target_params, 1) <= tolerance:
            return model, {
                "params": params,
                "knob_name": knob.name,
                "knob_value": mid,
                "iters": i + 1,
                "target": target_params,
                "tolerance": tolerance,
                "converged": True,
            }
        if params < target_params:
            lo = mid
        else:
            hi = mid

    if best is None:
        raise RuntimeError(f"scale_segmenter_to_budget({name}, {target_params}) failed")
    return best[1], {
        "params": best[2],
        "knob_name": knob.name,
        "knob_value": best[0],
        "iters": max_iters,
        "target": target_params,
        "tolerance": tolerance,
        "converged": False,
    }
