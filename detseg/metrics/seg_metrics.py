"""Dense-segmentation metrics: mIoU, Dice, pixel accuracy, boundary F1.

All functions operate on numpy arrays. Masks are expected to be
already-argmaxed integer arrays of shape `(N, L)` with values in
`{0, 1, ..., num_classes - 1}`. Class 0 is reserved for background and
excluded from mIoU / per-class IoU aggregation (PASCAL VOC convention).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def _boundary_positions(mask: np.ndarray) -> np.ndarray:
    """Return indices `t` where `mask[t] != mask[t+1]` in a 1D array."""
    if mask.size < 2:
        return np.zeros(0, dtype=np.int64)
    return np.nonzero(mask[1:] != mask[:-1])[0]


def _boundary_f1(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tol: int,
) -> Dict[str, float]:
    """Compute boundary TP/FP/FN counts for a single (L,) pair."""
    pred_b = _boundary_positions(pred_mask)
    gt_b = _boundary_positions(gt_mask)

    tp = 0
    matched_gt = np.zeros(len(gt_b), dtype=bool)
    for pb in pred_b:
        if len(gt_b) == 0:
            continue
        diffs = np.abs(gt_b - pb)
        best = int(np.argmin(diffs))
        if diffs[best] <= tol and not matched_gt[best]:
            tp += 1
            matched_gt[best] = True

    fp = int(len(pred_b) - tp)
    fn = int(len(gt_b) - matched_gt.sum())
    return {"tp": tp, "fp": fp, "fn": fn}


def compute_seg_metrics(
    pred_masks: np.ndarray,
    gt_masks: np.ndarray,
    num_classes: int,
    boundary_tol: int = 10,
) -> Dict[str, object]:
    """Compute dense-segmentation metrics over a batch of (N, L) masks.

    Returns
    -------
    dict with keys
        mIoU            : mean IoU over non-background classes
        iou_per_class   : list of per-class IoU (length `num_classes`;
                          background entry is `nan`)
        dice_mean       : mean Dice over non-background classes
        dice_per_class  : list of per-class Dice
        pixel_acc       : overall pixel accuracy
        boundary_f1     : F1 of boundary positions within `boundary_tol`
    """
    pred_masks = np.asarray(pred_masks)
    gt_masks = np.asarray(gt_masks)
    if pred_masks.shape != gt_masks.shape:
        raise ValueError(
            f"shape mismatch: pred={pred_masks.shape} gt={gt_masks.shape}"
        )
    if pred_masks.ndim != 2:
        raise ValueError(f"expected 2D arrays (N, L), got {pred_masks.ndim}D")

    # Per-class IoU / Dice.
    iou_per_class: List[float] = []
    dice_per_class: List[float] = []
    for c in range(num_classes):
        pred_c = (pred_masks == c)
        gt_c = (gt_masks == c)
        inter = float(np.logical_and(pred_c, gt_c).sum())
        union = float(np.logical_or(pred_c, gt_c).sum())
        sum_both = float(pred_c.sum() + gt_c.sum())

        if c == 0:
            # Background: record for completeness but exclude from mIoU.
            iou = float("nan")
            dice = float("nan")
        else:
            iou = (inter / union) if union > 0 else 0.0
            dice = (2.0 * inter / sum_both) if sum_both > 0 else 0.0
        iou_per_class.append(iou)
        dice_per_class.append(dice)

    non_bg_ious = [v for v in iou_per_class[1:] if v == v]  # drop NaN
    non_bg_dices = [v for v in dice_per_class[1:] if v == v]
    m_iou = float(np.mean(non_bg_ious)) if non_bg_ious else 0.0
    m_dice = float(np.mean(non_bg_dices)) if non_bg_dices else 0.0

    # Overall pixel accuracy.
    pixel_acc = float((pred_masks == gt_masks).mean())

    # Boundary F1 (aggregated over samples).
    tp = fp = fn = 0
    for i in range(pred_masks.shape[0]):
        c = _boundary_f1(pred_masks[i], gt_masks[i], tol=boundary_tol)
        tp += c["tp"]
        fp += c["fp"]
        fn += c["fn"]
    if tp + fp == 0 or tp + fn == 0:
        b_f1 = 0.0
    else:
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        b_f1 = (2.0 * precision * recall / (precision + recall)
                if (precision + recall) > 0 else 0.0)

    return {
        "mIoU": m_iou,
        "iou_per_class": iou_per_class,
        "dice_mean": m_dice,
        "dice_per_class": dice_per_class,
        "pixel_acc": pixel_acc,
        "boundary_f1": float(b_f1),
    }
