"""Unit tests for TIDE-1D error decomposition.

These tests build hand-crafted prediction / ground-truth pairs whose
expected TIDE labels are obvious, then assert that ``compute_tide`` and
``compute_tide_dap`` recover them.

Run with::

    python -m detseg.tests.test_tide
"""

from __future__ import annotations

import math

from detseg.metrics.tide import (
    classify_predictions,
    compute_tide,
    compute_tide_dap,
    summarize_tide,
)


NUM_CLASSES = 3


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────
def _gt(*rows):
    """Make a single-sample GT list ``[(class, left, right), ...]``."""
    return list(rows)


def _pred(*rows):
    """Make a single-sample prediction list ``[(class, score, l, r), ...]``."""
    return list(rows)


# ──────────────────────────────────────────────────────────────────────
# Basic match types
# ──────────────────────────────────────────────────────────────────────
def test_pure_tp():
    """Perfect prediction: one TP, no other errors."""
    gts = [_gt((0, 100.0, 200.0))]
    preds = [_pred((0, 0.9, 100.0, 200.0))]
    summary = compute_tide(preds, gts, num_classes=NUM_CLASSES, main_iou=0.5)
    assert summary["counts"]["TP"] == 1
    for t in ("cls", "loc", "dup", "bg", "missed"):
        assert summary["counts"][t] == 0


def test_duplicate_is_dup_not_tp():
    """Second prediction on the same GT is a duplicate, not a TP."""
    gts = [_gt((0, 100.0, 200.0))]
    preds = [_pred(
        (0, 0.95, 100.0, 200.0),   # winner -> TP
        (0, 0.80, 105.0, 195.0),   # overlapping same-class -> dup
    )]
    summary = compute_tide(preds, gts, num_classes=NUM_CLASSES, main_iou=0.5)
    assert summary["counts"]["TP"] == 1
    assert summary["counts"]["dup"] == 1


def test_score_ordering_breaks_tp_vs_dup_tie():
    """The higher-scoring prediction on a GT becomes TP; lower-scoring is dup."""
    gts = [_gt((0, 100.0, 200.0))]
    preds_high_first = [_pred(
        (0, 0.90, 100.0, 200.0),   # higher score, perfect iou -> TP
        (0, 0.50, 110.0, 210.0),   # lower score, also matches -> dup
    )]
    preds_low_first = [_pred(
        (0, 0.50, 110.0, 210.0),   # lower score, order reversed
        (0, 0.90, 100.0, 200.0),
    )]
    s1 = compute_tide(preds_high_first, gts, num_classes=NUM_CLASSES)
    s2 = compute_tide(preds_low_first, gts, num_classes=NUM_CLASSES)
    # Same result regardless of input ordering — TIDE must sort by score.
    assert s1["counts"] == s2["counts"]
    assert s1["counts"]["TP"] == 1
    assert s1["counts"]["dup"] == 1


def test_classification_error():
    """Well-localised prediction with the wrong class -> cls error."""
    gts = [_gt((0, 100.0, 200.0))]
    preds = [_pred((1, 0.9, 100.0, 200.0))]   # correct box, wrong class
    summary = compute_tide(preds, gts, num_classes=NUM_CLASSES, main_iou=0.5)
    assert summary["counts"]["cls"] == 1
    assert summary["counts"]["TP"] == 0
    # The ground truth is never claimed -> it's missed.
    assert summary["counts"]["missed"] == 1


def test_localisation_error():
    """Right class, IoU in [bg_iou, main_iou) -> loc error."""
    # IoU(pred, gt) with pred=(150, 250) and gt=(100, 200):
    # intersect = 50, union = 150 -> iou ≈ 0.33, below main_iou=0.5 but
    # above bg_iou=0.1.
    gts = [_gt((0, 100.0, 200.0))]
    preds = [_pred((0, 0.9, 150.0, 250.0))]
    summary = compute_tide(preds, gts, num_classes=NUM_CLASSES, main_iou=0.5, bg_iou=0.1)
    assert summary["counts"]["loc"] == 1
    assert summary["counts"]["TP"] == 0


def test_background_false_positive():
    """Prediction with no overlapping GT of any class -> bg."""
    gts = [_gt((0, 100.0, 200.0))]
    preds = [_pred((2, 0.8, 10000.0, 10100.0))]  # far from the GT
    summary = compute_tide(preds, gts, num_classes=NUM_CLASSES)
    assert summary["counts"]["bg"] == 1


def test_missed_count_matches_unclaimed_gt():
    """missed = total_GT minus GTs claimed by some TP."""
    gts = [_gt(
        (0, 100.0, 200.0),   # will be claimed
        (1, 500.0, 600.0),   # unclaimed -> missed
        (2, 900.0, 1000.0),  # unclaimed -> missed
    )]
    preds = [_pred((0, 0.9, 100.0, 200.0))]
    summary = compute_tide(preds, gts, num_classes=NUM_CLASSES)
    assert summary["counts"]["TP"] == 1
    assert summary["counts"]["missed"] == 2


# ──────────────────────────────────────────────────────────────────────
# Aggregation integrity
# ──────────────────────────────────────────────────────────────────────
def test_fractions_sum_to_one_across_prediction_types():
    """The five prediction-side types (TP + cls + loc + dup + bg) cover every
    prediction exactly once, so their fractions must sum to 1."""
    gts = [_gt(
        (0, 100.0, 200.0),
        (1, 500.0, 600.0),
    )]
    preds = [_pred(
        (0, 0.9, 100.0, 200.0),   # TP
        (0, 0.7, 110.0, 190.0),   # dup
        (1, 0.8, 500.0, 600.0),   # TP
        (2, 0.6, 500.0, 600.0),   # cls (right box, wrong class -> iou>=main)
        (0, 0.5, 550.0, 700.0),   # loc on class 1's gt? wrong class. Should be bg or cls.
        (2, 0.4, 50000.0, 50100.0),  # bg
    )]
    summary = compute_tide(preds, gts, num_classes=NUM_CLASSES)
    pred_types = ("TP", "cls", "loc", "dup", "bg")
    s = sum(summary["counts"][t] for t in pred_types)
    assert s == sum(len(p) for p in preds), f"{summary['counts']}"
    frac_sum = sum(summary["fractions"][t] for t in pred_types)
    assert math.isclose(frac_sum, 1.0, abs_tol=1e-6)


def test_per_class_sum_matches_total():
    """Per-class counts must sum (across classes) to the overall counts."""
    gts = [_gt((0, 100.0, 200.0), (1, 500.0, 600.0))]
    preds = [_pred(
        (0, 0.9, 100.0, 200.0),
        (1, 0.8, 505.0, 605.0),
        (2, 0.7, 10000.0, 10050.0),
    )]
    summary = compute_tide(preds, gts, num_classes=NUM_CLASSES)
    for t in ("TP", "cls", "loc", "dup", "bg"):
        per_class = sum(summary["per_class_counts"][c][t] for c in range(NUM_CLASSES))
        assert per_class == summary["counts"][t], f"{t}: {per_class} != {summary['counts'][t]}"


# ──────────────────────────────────────────────────────────────────────
# DeltaAP
# ──────────────────────────────────────────────────────────────────────
def test_dap_baseline_equals_direct_map():
    """DeltaAP baseline must equal a direct mAP@0.5 computation."""
    from detseg.metrics.map1d import compute_map1d

    gts = [_gt((0, 100.0, 200.0), (1, 500.0, 600.0))]
    preds = [_pred(
        (0, 0.9, 100.0, 200.0),
        (1, 0.6, 520.0, 640.0),   # class 1, iou = 80/140 ≈ 0.57 with (500,600)? no: intersect = min(600,640)-max(500,520) = 80, union = 140, iou=0.57.
    )]
    dap = compute_tide_dap(preds, gts, num_classes=NUM_CLASSES, iou_thresh=0.5)
    direct = compute_map1d(preds, gts, num_classes=NUM_CLASSES, iou_thresholds=(0.5,))
    assert math.isclose(dap["baseline"], direct["mAP@0.5"], abs_tol=1e-6)


def test_dap_all_fixed_reaches_one_when_gts_coverable():
    """When every GT has at least one prediction whose box can be snapped,
    mAP_all_fixed should be 1.0 (all GTs claimed, no unmatched FN)."""
    gts = [_gt((0, 100.0, 200.0), (1, 500.0, 600.0))]
    preds = [_pred(
        (0, 0.9, 100.0, 200.0),    # already a TP for class 0
        (1, 0.8, 550.0, 700.0),    # loc error: right class, iou ≈ 0.33
    )]
    dap = compute_tide_dap(preds, gts, num_classes=NUM_CLASSES, iou_thresh=0.5)
    # Snapping the loc error to the GT makes it a perfect TP.
    assert math.isclose(dap["mAP_all_fixed"], 1.0, abs_tol=1e-6)
    # Since we went from some baseline to 1.0, DeltaAP_fn = 0.
    assert math.isclose(dap["DeltaAP_fn"], 0.0, abs_tol=1e-6)


def test_dap_cls_error_gives_positive_delta():
    """Fixing a pure cls error (right box, wrong class) must improve mAP."""
    gts = [_gt((0, 100.0, 200.0))]
    preds = [_pred((1, 0.9, 100.0, 200.0))]  # cls error
    dap = compute_tide_dap(preds, gts, num_classes=NUM_CLASSES, iou_thresh=0.5)
    assert dap["baseline"] < 1e-6
    assert dap["DeltaAP_cls"] > 0.0


if __name__ == "__main__":
    import sys
    import traceback
    tests = [
        test_pure_tp,
        test_duplicate_is_dup_not_tp,
        test_score_ordering_breaks_tp_vs_dup_tie,
        test_classification_error,
        test_localisation_error,
        test_background_false_positive,
        test_missed_count_matches_unclaimed_gt,
        test_fractions_sum_to_one_across_prediction_types,
        test_per_class_sum_matches_total,
        test_dap_baseline_equals_direct_map,
        test_dap_all_fixed_reaches_one_when_gts_coverable,
        test_dap_cls_error_gives_positive_delta,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
            traceback.print_exc()
    if failed:
        sys.exit(1)
