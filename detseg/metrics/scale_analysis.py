"""Scale-sensitive breakdowns of detection performance.

Three analyses, all computed from a single prediction / ground-truth dump:

- ``ap_by_duration_quartile``  : bin events by duration quartile (Q1..Q4
  + an optional "outlier" bin beyond the 95th percentile) and report AP
  per bin. This is the figure that tells the long-signal story.
- ``ap_by_density_tercile``    : group samples by their event count (low/mid/high terciles). ``ap_by_density_quartile`` remains as a deprecated alias.
  quartile (few-event / many-event signals) and report AP per group.
  Exposes NMS pathologies in dense regions.
- ``collect_scale_metrics``    : one-shot convenience that returns both
  as well as the overall duration statistics.

A fourth analysis (``ap_vs_window_length``) is NOT implemented here
because it requires re-evaluating the model at different input lengths
at runtime — it lives in ``detseg/eval/ap_vs_window.py`` (the
orchestrator), which calls ``compute_map1d`` directly.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from detseg.metrics.map1d import compute_map1d


def _duration_of_gt(gt: tuple) -> float:
    return float(gt[2] - gt[1])


def _gather_gt_durations(
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
) -> np.ndarray:
    durations: list[float] = []
    for gts in ground_truths:
        for g in gts:
            durations.append(_duration_of_gt(g))
    return np.asarray(durations, dtype=np.float64)


def _gather_density(
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
) -> np.ndarray:
    return np.asarray([len(g) for g in ground_truths], dtype=np.int64)


def ap_by_duration_quartile(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    iou_thresholds: Sequence[float] = (0.3, 0.5, 0.7),
    quartile_edges: Sequence[float] | None = None,
) -> dict:
    """AP computed separately on short / medium / long / very-long events.

    A ground-truth event is assigned to a duration bin based on the
    ``quartile_edges`` (defaults to the data-driven 25/50/75 percentiles).
    Predictions are *not* filtered by duration — they keep competing for
    every GT regardless of length — but inside each bin only GTs of that
    bin count toward recall.

    Implementation: we rewrite the ground truths keeping only the GTs of
    the target bin, and recompute mAP. This mirrors how detection papers
    report "AP_small / AP_medium / AP_large" on COCO.
    """
    durations = _gather_gt_durations(ground_truths)
    if durations.size == 0:
        return {"bins": [], "overall": {}}
    if quartile_edges is None:
        edges = np.quantile(durations, [0.25, 0.5, 0.75])
    else:
        edges = np.asarray(quartile_edges, dtype=np.float64)

    bins: list[tuple[str, float, float]] = [
        ("short", 0.0, float(edges[0])),
        ("medium", float(edges[0]), float(edges[1])),
        ("long", float(edges[1]), float(edges[2])),
        ("very_long", float(edges[2]), float("inf")),
    ]

    out: dict = {"bins": [], "edges": edges.tolist()}
    for label, lo, hi in bins:
        gts_bin: list[list[tuple[int, float, float]]] = []
        for gts in ground_truths:
            gts_bin.append(
                [g for g in gts if (lo <= _duration_of_gt(g) < hi) or
                 (hi == float("inf") and _duration_of_gt(g) >= lo)]
            )
        metrics = compute_map1d(
            predictions, gts_bin, num_classes=num_classes, iou_thresholds=iou_thresholds
        )
        n_gt = sum(len(g) for g in gts_bin)
        out["bins"].append(
            {"label": label, "lo": lo, "hi": hi, "n_gt": n_gt, **{
                f"mAP@{t}": metrics[f"mAP@{t}"] for t in iou_thresholds
            }}
        )
    return out


def ap_by_density_tercile(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    iou_thresholds: Sequence[float] = (0.3, 0.5, 0.7),
    quartile_edges: Sequence[int] | None = None,
) -> dict:
    """AP computed separately on low-, mid-, and high-density signals.

    The sample's "density" is the number of GT events it contains. Split
    points are the 33rd and 67th percentile of per-sample GT counts —
    i.e. terciles (3 bins: low / mid / high), **not** quartiles. The
    argument ``quartile_edges`` is retained for back-compat but expects
    two edges producing 3 bins.

    Predictions / GTs from other samples are filtered out (per-bin
    sub-datasets), so mAP is computed on each stratum in isolation.
    """
    densities = _gather_density(ground_truths)
    if densities.size == 0:
        return {"bins": []}
    if quartile_edges is None:
        edges = np.quantile(densities.astype(float), [0.33, 0.67])
    else:
        edges = np.asarray(quartile_edges, dtype=np.float64)
    bins: list[tuple[str, float, float]] = [
        ("low", 0.0, float(edges[0])),
        ("mid", float(edges[0]), float(edges[1])),
        ("high", float(edges[1]), float("inf")),
    ]

    out: dict = {"bins": [], "edges": edges.tolist()}
    for label, lo, hi in bins:
        mask = (densities >= lo) & ((densities < hi) | (hi == float("inf")))
        indices = [i for i, m in enumerate(mask) if m]
        if not indices:
            out["bins"].append(
                {"label": label, "lo": lo, "hi": hi, "n_samples": 0, "n_gt": 0}
            )
            continue
        sub_preds = [predictions[i] for i in indices]
        sub_gts = [ground_truths[i] for i in indices]
        metrics = compute_map1d(
            sub_preds, sub_gts, num_classes=num_classes, iou_thresholds=iou_thresholds
        )
        n_gt = sum(len(g) for g in sub_gts)
        out["bins"].append(
            {
                "label": label,
                "lo": lo,
                "hi": hi,
                "n_samples": len(indices),
                "n_gt": n_gt,
                **{f"mAP@{t}": metrics[f"mAP@{t}"] for t in iou_thresholds},
            }
        )
    return out


def collect_scale_metrics(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    iou_thresholds: Sequence[float] = (0.3, 0.5, 0.7),
) -> dict:
    """One-shot bundle: duration breakdown + density breakdown + stats."""
    durations = _gather_gt_durations(ground_truths)
    stats = {}
    if durations.size > 0:
        stats = {
            "duration_min": float(durations.min()),
            "duration_max": float(durations.max()),
            "duration_mean": float(durations.mean()),
            "duration_median": float(np.median(durations)),
            "duration_p25": float(np.quantile(durations, 0.25)),
            "duration_p75": float(np.quantile(durations, 0.75)),
            "duration_p95": float(np.quantile(durations, 0.95)),
        }
    return {
        "duration_stats": stats,
        "by_duration": ap_by_duration_quartile(
            predictions, ground_truths, num_classes, iou_thresholds
        ),
        "by_density": ap_by_density_tercile(
            predictions, ground_truths, num_classes, iou_thresholds
        ),
    }


def ap_by_density_quartile(*args, **kwargs):
    """Deprecated alias of :func:`ap_by_density_tercile` (uses terciles).

    The original name was historically incorrect (3 bins ≠ quartiles).
    Kept for back-compat; emits a DeprecationWarning on first call.
    """
    import warnings
    warnings.warn(
        "ap_by_density_quartile is deprecated; use ap_by_density_tercile. "
        "The function has always returned 3 bins (low/mid/high) split at "
        "the 33rd/67th percentile of GT counts per sample — terciles, not "
        "quartiles. Rename your calls.",
        DeprecationWarning,
        stacklevel=2,
    )
    return ap_by_density_tercile(*args, **kwargs)
