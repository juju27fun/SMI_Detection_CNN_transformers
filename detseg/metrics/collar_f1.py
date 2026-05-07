"""Collar-based / tolerance-based detection F1 (sed_eval style).

For domains with fuzzy boundaries (bio-signals, audio, IMU), strict IoU
over-penalises small localisation errors. The tolerance metric instead
requires only that:

    |pred.left - gt.left| <= collar_left   AND
    |pred.right - gt.right| <= collar_right   AND
    pred.class == gt.class

By default ``collar_left == collar_right``, but the two ends can be
decoupled (e.g. when event onsets are easier to detect than offsets).

Two useful collar regimes to report side by side:

- **tight**  : a few samples (say ``collar = 5`` at an input length of
  16 384 — i.e. ~0.03 % of the signal). Close to strict IoU.
- **loose**  : a larger collar (say ``collar = 50``, i.e. ~0.3 %). Captures
  the "is the event roughly where it should be" question.
"""

from __future__ import annotations

from typing import Iterable, List, Literal, Sequence, Tuple

import numpy as np


def _collar_match(
    pred_left: float,
    pred_right: float,
    gt_left: float,
    gt_right: float,
    collar_left: float,
    collar_right: float,
) -> bool:
    return (
        abs(pred_left - gt_left) <= collar_left
        and abs(pred_right - gt_right) <= collar_right
    )


def compute_collar_f1(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    collar: float | Tuple[float, float],
    score_thresh: float,
    collar_mode: Literal["absolute", "relative_duration"] = "absolute",
) -> dict:
    """Compute tolerance-based TP / FP / FN and the resulting P / R / F1.

    Parameters
    ----------
    predictions : list of per-sample ``(class, score, left, right)``.
    ground_truths : list of per-sample ``(class, left, right)``.
    num_classes : int
    collar : float or (float, float)
        Onset tolerance. If a scalar is given, the same value is applied
        to both endpoints; if a pair, ``(onset_collar, offset_collar)``.
        Units depend on ``collar_mode``.
    score_thresh : float
        Minimum confidence for a prediction to be considered. Required —
        passing 0.0 here means every decoded prediction counts, including
        the very low-confidence tail.
    collar_mode : {"absolute", "relative_duration"}, default "absolute"
        ``"absolute"`` (default): collar is a fixed number of input samples.
        ``"relative_duration"``: collar is a fraction of each GT interval's
        duration (``effective = collar * (gt_right - gt_left)``), matching
        the default behaviour of ``sed_eval``.
    """
    if isinstance(collar, (int, float)):
        collar_left = collar_right = float(collar)
    else:
        collar_left, collar_right = float(collar[0]), float(collar[1])
    if collar_mode not in ("absolute", "relative_duration"):
        raise ValueError(
            f"collar_mode must be 'absolute' or 'relative_duration', got {collar_mode!r}"
        )

    per_class: List[dict] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    for c in range(num_classes):
        tp = 0
        fp = 0
        fn = 0
        for preds_i, gts_i in zip(predictions, ground_truths):
            p_cls = [
                (score, l, r)
                for cid, score, l, r in preds_i
                if int(cid) == c and score >= score_thresh
            ]
            p_cls.sort(key=lambda row: row[0], reverse=True)
            gt_cls = [(l, r) for cid, l, r in gts_i if int(cid) == c]
            matched = [False] * len(gt_cls)
            for _, pl, pr in p_cls:
                best_idx = -1
                best_slack = float("inf")
                for j, (gl, gr) in enumerate(gt_cls):
                    if matched[j]:
                        continue
                    if collar_mode == "relative_duration":
                        duration = max(gr - gl, 1.0)
                        eff_left = collar_left * duration
                        eff_right = collar_right * duration
                    else:
                        eff_left = collar_left
                        eff_right = collar_right
                    if _collar_match(pl, pr, gl, gr, eff_left, eff_right):
                        slack = abs(pl - gl) + abs(pr - gr)
                        if slack < best_slack:
                            best_slack = slack
                            best_idx = j
                if best_idx >= 0:
                    matched[best_idx] = True
                    tp += 1
                else:
                    fp += 1
            fn += sum(1 for m in matched if not m)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_class.append(
            {
                "precision": p, "recall": r, "f1": f1,
                "support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            }
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    supported = [pc for pc in per_class if pc["support"] > 0]
    if supported:
        macro_p = float(np.mean([pc["precision"] for pc in supported]))
        macro_r = float(np.mean([pc["recall"] for pc in supported]))
        macro_f1 = float(np.mean([pc["f1"] for pc in supported]))
    else:
        macro_p = macro_r = macro_f1 = 0.0
    return {
        "per_class": per_class,
        "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f1},
        "macro": {"precision": macro_p, "recall": macro_r, "f1": macro_f1},
        "collar": (collar_left, collar_right),
        "collar_mode": collar_mode,
    }


def report_collar_f1_tight_loose(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    tight_collar: float = 5.0,
    loose_collar: float = 50.0,
    score_thresh: float = 0.0,
    collar_mode: Literal["absolute", "relative_duration"] = "absolute",
) -> dict:
    """Convenience helper returning both a tight and a loose collar report."""
    tight = compute_collar_f1(
        predictions, ground_truths, num_classes,
        collar=tight_collar, score_thresh=score_thresh,
        collar_mode=collar_mode,
    )
    loose = compute_collar_f1(
        predictions, ground_truths, num_classes,
        collar=loose_collar, score_thresh=score_thresh,
        collar_mode=collar_mode,
    )
    return {"tight": tight, "loose": loose}
