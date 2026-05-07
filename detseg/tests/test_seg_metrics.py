"""Sanity tests for the segmentation metrics + mask↔intervals round-trip."""

from __future__ import annotations

import numpy as np

from detseg.data.seg_dataset import intervals_to_mask
from detseg.metrics import compute_seg_metrics, mask_to_intervals


def test_perfect_prediction_gives_one():
    L = 1024
    gt = np.zeros((1, L), dtype=np.int64)
    gt[0, 100:200] = 1
    gt[0, 400:600] = 2
    gt[0, 700:800] = 3
    pred = gt.copy()
    m = compute_seg_metrics(pred, gt, num_classes=4)
    assert abs(m["mIoU"] - 1.0) < 1e-9, m
    assert abs(m["dice_mean"] - 1.0) < 1e-9, m
    assert abs(m["pixel_acc"] - 1.0) < 1e-9, m
    assert abs(m["boundary_f1"] - 1.0) < 1e-9, m
    print("OK perfect:", {k: v for k, v in m.items() if k != "iou_per_class"
                          and k != "dice_per_class"})


def test_all_background_prediction_gives_zero_miou():
    L = 1024
    gt = np.zeros((1, L), dtype=np.int64)
    gt[0, 100:300] = 1
    gt[0, 500:700] = 2
    pred = np.zeros_like(gt)  # all background
    m = compute_seg_metrics(pred, gt, num_classes=4)
    assert m["mIoU"] == 0.0, m
    # Pixel acc is the bg-recovery rate, not zero.
    assert m["pixel_acc"] > 0.0, m
    print("OK all-bg:", {"mIoU": m["mIoU"], "pixel_acc": round(m["pixel_acc"], 4)})


def test_partial_overlap():
    L = 1024
    gt = np.zeros((1, L), dtype=np.int64)
    gt[0, 100:200] = 1                     # 100 px of class 1
    pred = np.zeros_like(gt)
    pred[0, 150:250] = 1                   # 50 px overlap, 50 px FP
    m = compute_seg_metrics(pred, gt, num_classes=4)
    # IoU = 50 / (100+100-50) = 50/150 ≈ 0.333
    expected_iou = 50.0 / 150.0
    # mIoU averages over non-bg classes that are present (here only class 1).
    iou_c1 = m["iou_per_class"][1]
    assert abs(iou_c1 - expected_iou) < 1e-6, m
    print(f"OK partial overlap: iou_class1={iou_c1:.4f}")


def test_round_trip_intervals():
    """intervals_to_mask → mask_to_intervals should recover the originals."""
    L = 16384
    targets = np.array([
        [0, 0.10, 0.05],   # class 0, center 1638, width 819 -> [1229, 2048]
        [1, 0.40, 0.10],   # class 1, center 6554, width 1638 -> [5734, 7373]
        [2, 0.80, 0.08],   # class 2, center 13107, width 1310 -> [12452, 13762]
    ], dtype=np.float32)
    mask = intervals_to_mask(targets, L)
    recovered = mask_to_intervals(mask, min_length=10)
    assert len(recovered) == 3, f"got {len(recovered)} intervals: {recovered}"
    for orig_row, (cid, l, r) in zip(targets, recovered):
        expected_cid = int(orig_row[0])
        expected_left = round((orig_row[1] - orig_row[2] / 2) * L)
        expected_right = round((orig_row[1] + orig_row[2] / 2) * L)
        assert cid == expected_cid, f"class mismatch: got {cid} expected {expected_cid}"
        # Recovery is exact (mask boundaries), but rounding may differ by 1.
        assert abs(l - expected_left) <= 1, f"left mismatch: {l} vs {expected_left}"
        assert abs(r - expected_right) <= 1, f"right mismatch: {r} vs {expected_right}"
    print("OK round-trip intervals:", recovered)


def test_min_length_drops_short_runs():
    L = 1000
    mask = np.zeros(L, dtype=np.int64)
    mask[100:110] = 1     # too short (10 < 50)
    mask[300:400] = 2     # kept
    intervals = mask_to_intervals(mask, min_length=50)
    assert len(intervals) == 1, intervals
    cid, l, r = intervals[0]
    assert cid == 1   # label 2 → class id 1 after the k-1 mapping
    assert l == 300 and r == 400
    print("OK min_length filter:", intervals)


def test_boundary_f1_within_tolerance():
    L = 1024
    gt = np.zeros((1, L), dtype=np.int64)
    gt[0, 100:200] = 1                          # boundaries at 99→100 and 199→200
    pred = np.zeros_like(gt)
    pred[0, 105:198] = 1                        # boundaries at 104→105 and 197→198
    # Both predicted boundaries are within ±10 of a gt boundary, so F1 = 1.
    m = compute_seg_metrics(pred, gt, num_classes=4, boundary_tol=10)
    assert abs(m["boundary_f1"] - 1.0) < 1e-9, m
    print(f"OK boundary tolerance: bf1={m['boundary_f1']:.4f}")


if __name__ == "__main__":
    test_perfect_prediction_gives_one()
    test_all_background_prediction_gives_zero_miou()
    test_partial_overlap()
    test_round_trip_intervals()
    test_min_length_drops_short_runs()
    test_boundary_f1_within_tolerance()
    print("\nAll segmentation metrics tests passed.")
