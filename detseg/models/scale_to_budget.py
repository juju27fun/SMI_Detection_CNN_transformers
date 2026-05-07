"""Scale a backbone to a target parameter budget.

Motivation: comparing CNN vs transformer at very different parameter
counts conflates architecture with capacity. The directive requires each
architecture to be produced at 2-3 fixed budgets (e.g. 500 K, 2 M, 10 M)
so the Pareto plot is honest. This module provides a generic search
helper plus per-backbone hints for which hyperparameter to vary.

Approach: binary search over a single scalar knob (the width multiplier
or the number of filters) of a backbone factory. At each trial we
instantiate the model, count parameters, and halve / double the knob
until the count falls within ``tolerance`` of ``target_params``.

Per-backbone default knobs (edit in ``_KNOBS`` to add new backbones):

- ``fcn1d``       — ``channels=(c, 2c, c)`` scaled by the knob.
- ``resnet1d``    — ``base_width`` as the knob.
- ``inception1d`` — ``num_filters`` as the knob.
- ``tcn1d``       — ``channels`` scaled uniformly by the knob.
- ``conv1d_gap``  — ``width_mult`` (float).

For non-CNN backbones (DETR, Swin) override ``knob_name`` and ``knob_type``
via the helper's ``override`` kwarg.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch.nn as nn

from detseg.models.backbones import (
    Conv1DGAPBackbone,
    ConvNeXt1DBackbone,
    FCN1DBackbone,
    InceptionTime1DBackbone,
    PatchTST1DBackbone,
    ResNet1DBackbone,
    Swin1DBackbone,
    TCN1DBackbone,
)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class _Knob:
    """How a scalar knob maps to the backbone factory."""

    name: str                  # kwarg name in the factory, e.g. "base_width"
    kind: str                  # 'int' or 'float'
    default: float
    min_value: float
    max_value: float
    # Optional: function that turns the scalar into the actual kwarg dict
    # (use when the knob controls a tuple, e.g. FCN channels).
    to_kwargs: Callable[[float], dict] | None = None


def _fcn_knob(w: float) -> dict:
    c = max(int(round(w)), 4)
    return {"channels": (c, 2 * c, c)}


def _tcn_knob(w: float) -> dict:
    base = max(int(round(w)), 4)
    channels = (base, base, base, int(1.5 * base), int(1.5 * base), 2 * base, 2 * base, 2 * base)
    return {"channels": tuple(max(c, 4) for c in channels)}


def _swin_knob(w: float) -> dict:
    dim = max(int(round(w / 8) * 8), 16)  # multiple of 8 for nhead divisibility
    return {"embed_dim": dim}


def _convnext_knob(w: float) -> dict:
    stem = max(int(round(w / 8) * 8), 16)
    return {"stem_dim": stem, "widths": (stem, stem * 2, stem * 4)}


def _patchtst_knob(w: float) -> dict:
    # Multiple of 8 so embed_dim stays divisible by num_heads (default 4 or 8).
    dim = max(int(round(w / 8) * 8), 16)
    return {"embed_dim": dim}


_KNOBS: dict[str, tuple[type, _Knob]] = {
    "fcn1d": (
        FCN1DBackbone,
        _Knob(name="channels", kind="float", default=128, min_value=8, max_value=1024, to_kwargs=_fcn_knob),
    ),
    "resnet1d": (
        ResNet1DBackbone,
        _Knob(name="base_width", kind="int", default=64, min_value=4, max_value=512),
    ),
    "inception1d": (
        InceptionTime1DBackbone,
        _Knob(name="num_filters", kind="int", default=32, min_value=4, max_value=256),
    ),
    "tcn1d": (
        TCN1DBackbone,
        _Knob(name="channels", kind="float", default=64, min_value=8, max_value=512, to_kwargs=_tcn_knob),
    ),
    "conv1d_gap": (
        Conv1DGAPBackbone,
        _Knob(name="width_mult", kind="float", default=1.0, min_value=0.1, max_value=4.0),
    ),
    "swin1d": (
        Swin1DBackbone,
        _Knob(name="embed_dim", kind="float", default=64, min_value=16, max_value=512, to_kwargs=_swin_knob),
    ),
    "convnext1d": (
        ConvNeXt1DBackbone,
        _Knob(name="stem_dim", kind="float", default=64, min_value=16, max_value=512, to_kwargs=_convnext_knob),
    ),
    "patchtst": (
        PatchTST1DBackbone,
        _Knob(name="embed_dim", kind="float", default=128, min_value=16, max_value=512, to_kwargs=_patchtst_knob),
    ),
}


def _instantiate(cls: type, knob: _Knob, value: float, extra_kwargs: dict) -> nn.Module:
    kwargs = dict(extra_kwargs)
    if knob.to_kwargs is not None:
        kwargs.update(knob.to_kwargs(value))
    else:
        kwargs[knob.name] = int(round(value)) if knob.kind == "int" else float(value)
    return cls(**kwargs)


def scale_to_budget(
    name: str,
    target_params: int,
    tolerance: float = 0.2,
    max_iters: int = 25,
    extra_kwargs: dict | None = None,
    override: _Knob | None = None,
) -> tuple[nn.Module, dict]:
    """Build a backbone of ``name`` with ``~target_params`` parameters.

    Parameters
    ----------
    name : str
        Key into ``_KNOBS`` (or any custom factory passed via ``override``).
    target_params : int
        Target parameter count.
    tolerance : float, default 0.2
        Accept any instantiation with
        ``|params - target| / target <= tolerance``.
    max_iters : int, default 25
        Hard cap on the search; raises ``RuntimeError`` if not converged.
    extra_kwargs : dict, optional
        Extra kwargs forwarded to the backbone factory (e.g.
        ``final_stride``, ``proj_channels``).
    override : _Knob, optional
        Supply a custom knob (useful for transformer backbones not listed
        in ``_KNOBS``).

    Returns
    -------
    (model, info) : tuple
        ``info`` has ``params``, ``knob_value``, ``iters``, ``target``.
    """
    extra_kwargs = dict(extra_kwargs or {})
    if override is not None:
        if name not in _KNOBS:
            raise ValueError(f"override given but {name!r} not in known backbones")
        cls, _ = _KNOBS[name]
        knob = override
    elif name in _KNOBS:
        cls, knob = _KNOBS[name]
    else:
        raise ValueError(f"unknown backbone {name!r}; register it in _KNOBS or pass override")

    lo, hi = knob.min_value, knob.max_value
    best: tuple[float, nn.Module, int] | None = None
    for i in range(max_iters):
        mid = (lo + hi) / 2
        try:
            model = _instantiate(cls, knob, mid, extra_kwargs)
        except Exception:
            # Some knob values may be invalid (e.g. channel counts that
            # violate GroupNorm divisibility). Shrink the high side.
            hi = mid
            continue
        n = _count_params(model)
        if best is None or abs(n - target_params) < abs(best[2] - target_params):
            best = (mid, model, n)
        if abs(n - target_params) / max(target_params, 1) <= tolerance:
            return model, {
                "params": n,
                "knob_value": mid,
                "iters": i + 1,
                "target": target_params,
                "tolerance": tolerance,
            }
        if n < target_params:
            lo = mid
        else:
            hi = mid
    if best is None:
        raise RuntimeError(f"scale_to_budget({name}, {target_params}) failed without instantiation")
    return best[1], {
        "params": best[2],
        "knob_value": best[0],
        "iters": max_iters,
        "target": target_params,
        "tolerance": tolerance,
        "converged": False,
    }


BUDGETS: tuple[int, int, int] = (500_000, 2_000_000, 10_000_000)
