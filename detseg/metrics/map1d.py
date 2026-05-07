"""1D mean Average Precision (mAP) over interval detections.

A prediction is `(class_id, score, left, right)` in absolute samples.
A ground-truth is `(class_id, left, right)` in absolute samples.

`compute_map1d` returns mAP over a list of IoU thresholds (0.3 / 0.5 / 0.7
by default), and the per-class APs at IoU=0.5.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np


def _iou_1d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise 1D IoU between two arrays of `[left, right]` boxes."""
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a_l = a[:, 0:1]
    a_r = a[:, 1:2]
    b_l = b[:, 0:1].T
    b_r = b[:, 1:2].T
    inter = np.maximum(0.0, np.minimum(a_r, b_r) - np.maximum(a_l, b_l))
    area_a = np.maximum(0.0, a_r - a_l)
    area_b = np.maximum(0.0, b_r - b_l)
    union = area_a + area_b - inter
    return inter / (union + 1e-9)


def _ap_at_iou(
    pred_boxes: np.ndarray,    # (N, 2)
    pred_scores: np.ndarray,   # (N,)
    pred_image_id: np.ndarray, # (N,)
    gt_boxes_per_image: dict,  # image_id -> (M, 2) array
    iou_thresh: float,
) -> float:
    """Compute average precision at a given IoU threshold (single class).

    Uses the all-points integration (no 11-point interpolation) — same as
    PASCAL VOC 2010+.
    """
    if pred_boxes.size == 0:
        return 0.0
    order = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[order]
    pred_image_id = pred_image_id[order]

    n_gt = sum(len(v) for v in gt_boxes_per_image.values())
    if n_gt == 0:
        return 0.0

    matched = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_boxes_per_image.items()}
    tp = np.zeros(len(pred_boxes))
    fp = np.zeros(len(pred_boxes))

    for k in range(len(pred_boxes)):
        img_id = int(pred_image_id[k])
        gt = gt_boxes_per_image.get(img_id)
        if gt is None or len(gt) == 0:
            fp[k] = 1
            continue
        ious = _iou_1d(pred_boxes[k:k + 1], gt)[0]
        best = int(np.argmax(ious))
        if ious[best] >= iou_thresh and not matched[img_id][best]:
            tp[k] = 1
            matched[img_id][best] = True
        else:
            fp[k] = 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    # Make precision monotonically decreasing (VOC 2010+ all-points)
    precision = np.concatenate(([1.0], precision, [0.0]))
    recall = np.concatenate(([0.0], recall, [1.0]))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])

    # Sum (recall_i+1 - recall_i) * precision_i+1
    indices = np.where(recall[1:] != recall[:-1])[0]
    ap = float(np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1]))
    return ap


def compute_map1d(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    iou_thresholds: Iterable[float] = (0.3, 0.5, 0.7),
) -> dict:
    """Compute mAP over a dataset.

    Parameters
    ----------
    predictions : list of length N
        Each entry is a list of `(class_id, score, left, right)` tuples.
    ground_truths : list of length N
        Each entry is a list of `(class_id, left, right)` tuples.
    num_classes : int
        Number of classes.
    iou_thresholds : iterable of float
        IoU thresholds to evaluate.

    Returns
    -------
    dict with keys:
        ``mAP@<iou>`` (float)               for each IoU threshold
        ``mAP_mean`` (float)                = mean over all IoU thresholds
        ``per_class_AP@0.5`` (list[float])  per-class AP at IoU=0.5
    """
    assert len(predictions) == len(ground_truths)

    # Per (class, image) precompute the gt arrays.
    # Classes with zero GT in the whole dataset are excluded from the mean
    # (PASCAL VOC convention), but their AP entry stays NaN for traceability.
    out = {}
    per_class_ap_at_05: List[float] = [float("nan")] * num_classes

    for iou_thresh in iou_thresholds:
        class_aps: List[float] = []
        for c in range(num_classes):
            # Build gt per image for this class
            gt_per_img = {}
            for img_id, gts in enumerate(ground_truths):
                cls_gts = [(l, r) for cid, l, r in gts if int(cid) == c]
                if cls_gts:
                    gt_per_img[img_id] = np.asarray(cls_gts, dtype=np.float64)
            n_gt = sum(len(v) for v in gt_per_img.values())
            if n_gt == 0:
                continue   # skip classes absent from ground truth
            # Build pred lists for this class
            p_boxes = []
            p_scores = []
            p_img = []
            for img_id, preds in enumerate(predictions):
                for cid, score, l, r in preds:
                    if int(cid) == c:
                        p_boxes.append([l, r])
                        p_scores.append(score)
                        p_img.append(img_id)
            p_boxes_np = np.asarray(p_boxes, dtype=np.float64) if p_boxes else np.zeros((0, 2))
            p_scores_np = np.asarray(p_scores, dtype=np.float64)
            p_img_np = np.asarray(p_img, dtype=np.int64)
            ap = _ap_at_iou(p_boxes_np, p_scores_np, p_img_np, gt_per_img, iou_thresh)
            class_aps.append(ap)
            if abs(iou_thresh - 0.5) < 1e-9:
                per_class_ap_at_05[c] = ap
        out[f"mAP@{iou_thresh}"] = float(np.mean(class_aps)) if class_aps else 0.0

    out["mAP_mean"] = float(np.mean([out[f"mAP@{t}"] for t in iou_thresholds]))
    out["per_class_AP@0.5"] = per_class_ap_at_05
    return out


def compute_map1d_coco(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
) -> dict:
    """COCO-style mAP summary.

    Evaluates mAP at IoU thresholds ``[0.5, 0.55, ..., 0.95]`` (10 points,
    step 0.05), plus the classical summary rows mAP@0.5 and mAP@0.75.

    Returns a dict with keys:
        ``mAP@0.5`` (float), ``mAP@0.75`` (float),
        ``mAP@[0.5:0.95]`` (float) — the COCO primary metric,
        ``mAP_per_iou`` (dict[float, float]) — AP at every evaluated IoU.
    """
    iou_grid = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    detailed = compute_map1d(
        predictions, ground_truths, num_classes=num_classes, iou_thresholds=iou_grid
    )
    per_iou = {t: detailed[f"mAP@{t}"] for t in iou_grid}
    return {
        "mAP@0.5": per_iou[0.5],
        "mAP@0.75": per_iou[0.75],
        "mAP@[0.5:0.95]": float(np.mean(list(per_iou.values()))),
        "mAP_per_iou": per_iou,
    }


def compute_prf_at_threshold(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    score_thresh: float,
    iou_thresh: float = 0.5,
) -> dict:
    """Per-class precision / recall / F1 at a fixed operating point.

    For each class independently, count:
        ``TP`` = predictions (score >= threshold, class = c) that match a
                 not-yet-claimed GT of class ``c`` with IoU >= iou_thresh;
        ``FP`` = remaining predictions of class ``c``;
        ``FN`` = ground truths of class ``c`` never matched.

    Returns
    -------
    dict with:
        ``per_class`` : list[dict] length num_classes — each dict has
            ``precision``, ``recall``, ``f1``, ``support`` (GT count).
        ``micro`` : dict with ``precision``/``recall``/``f1`` aggregated
            over all classes (TP/FP/FN summed across classes).
        ``macro`` : dict with unweighted mean of per-class P/R/F1 over
            classes with support > 0.
    """
    per_class: List[dict] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    for c in range(num_classes):
        tp = 0
        fp = 0
        fn = 0
        for img_id, (preds_i, gts_i) in enumerate(zip(predictions, ground_truths)):
            gt_cls_boxes = [(l, r) for cid, l, r in gts_i if int(cid) == c]
            p_cls = [
                (score, l, r)
                for cid, score, l, r in preds_i
                if int(cid) == c and score >= score_thresh
            ]
            p_cls.sort(key=lambda row: row[0], reverse=True)
            matched = [False] * len(gt_cls_boxes)
            if gt_cls_boxes:
                gt_arr = np.asarray(gt_cls_boxes, dtype=np.float64)
            else:
                gt_arr = np.zeros((0, 2), dtype=np.float64)
            for _, l, r in p_cls:
                if gt_arr.shape[0] == 0:
                    fp += 1
                    continue
                ious = _iou_1d(np.asarray([[l, r]], dtype=np.float64), gt_arr)[0]
                best = int(np.argmax(ious))
                if ious[best] >= iou_thresh and not matched[best]:
                    matched[best] = True
                    tp += 1
                else:
                    fp += 1
            fn += sum(1 for m in matched if not m)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class.append(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": tp + fn,
                "tp": tp,
                "fp": fp,
                "fn": fn,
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
    }


def pick_best_f1_threshold(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    iou_thresh: float = 0.5,
    thresholds: Iterable[float] | None = None,
) -> tuple[float, dict]:
    """Sweep a grid of score thresholds, return the one that maximises the
    macro-F1 (as the operating point to report on test). Also returns the
    associated ``compute_prf_at_threshold`` dict.

    Pick this on VAL data only — using test to pick the threshold leaks
    labels into the reported numbers.
    """
    if thresholds is None:
        thresholds = [round(0.05 * i, 3) for i in range(1, 20)]  # 0.05 .. 0.95
    best_thresh = 0.5
    best_f1 = -1.0
    best_report: dict = {}
    for t in thresholds:
        rep = compute_prf_at_threshold(
            predictions, ground_truths, num_classes,
            score_thresh=t, iou_thresh=iou_thresh,
        )
        f1 = rep["macro"]["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t
            best_report = rep
    return float(best_thresh), best_report
