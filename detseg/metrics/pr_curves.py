"""Per-class precision–recall curves and matched-detection confusion matrix.

The plotting pipeline consumes these:

- ``compute_pr_curves_per_class`` returns the full ``(recall, precision)``
  arrays at a fixed IoU threshold for each class — exactly the arrays
  needed for the ``per_class_pr_curves`` small-multiples figure
  recommended in ``directive.md``.

- ``compute_confusion_at_threshold`` returns a ``(K+1) × (K+1)`` matrix
  with a background row/column, reporting confusions between classes
  on detections matched by IoU (like ``directive.md`` asks for a
  "confusion matrix at your operating threshold, using matched
  detections"). Unmatched predictions land in row ``K`` ("bg→pred");
  unclaimed GTs land in column ``K`` ("gt→missed").

Both functions share the matching logic with ``compute_map1d`` so the
three metrics stay internally consistent.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from detseg.metrics.map1d import _iou_1d


def compute_pr_curves_per_class(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    iou_thresh: float = 0.5,
) -> Dict[int, Dict[str, List[float]]]:
    """Return raw PR curve per class at a given IoU threshold.

    For each class ``c`` the output dict holds:
        ``{"recall":  list[float],  "precision": list[float],
           "scores":  list[float],  "n_gt": int, "ap": float}``
    The three arrays share the same length and are sorted by descending
    score (same convention as the all-points VOC integration).

    Classes with zero ground-truths are reported with empty arrays and
    ``ap = nan`` so the caller can keep the class index stable.
    """
    out: Dict[int, Dict[str, List[float]]] = {}
    for c in range(num_classes):
        # Collect (score, box, image_id) for class c.
        pb, ps, pi = [], [], []
        gt_by_img: Dict[int, np.ndarray] = {}
        for img_id, preds_i in enumerate(predictions):
            for cid, score, l, r in preds_i:
                if int(cid) != c:
                    continue
                pb.append([float(l), float(r)])
                ps.append(float(score))
                pi.append(int(img_id))
        for img_id, gts_i in enumerate(ground_truths):
            rows = [(float(l), float(r)) for cid, l, r in gts_i if int(cid) == c]
            if rows:
                gt_by_img[img_id] = np.asarray(rows, dtype=np.float64)

        n_gt = sum(len(v) for v in gt_by_img.values())
        if not pb or n_gt == 0:
            out[c] = {
                "recall": [], "precision": [], "scores": [],
                "n_gt": int(n_gt), "ap": float("nan") if n_gt == 0 else 0.0,
            }
            continue

        pred_boxes = np.asarray(pb, dtype=np.float64)
        pred_scores = np.asarray(ps, dtype=np.float64)
        pred_image_id = np.asarray(pi, dtype=np.int64)

        order = np.argsort(-pred_scores)
        pred_boxes = pred_boxes[order]
        pred_scores = pred_scores[order]
        pred_image_id = pred_image_id[order]

        matched = {img: np.zeros(len(boxes), dtype=bool)
                   for img, boxes in gt_by_img.items()}
        tp = np.zeros(len(pred_boxes))
        fp = np.zeros(len(pred_boxes))
        for k in range(len(pred_boxes)):
            img = int(pred_image_id[k])
            gts = gt_by_img.get(img)
            if gts is None or len(gts) == 0:
                fp[k] = 1
                continue
            ious = _iou_1d(pred_boxes[k:k + 1], gts)[0]
            best = int(np.argmax(ious))
            if ious[best] >= iou_thresh and not matched[img][best]:
                tp[k] = 1
                matched[img][best] = True
            else:
                fp[k] = 1

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recall = (cum_tp / n_gt).tolist()
        precision = (cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)).tolist()

        # Also report the AP via the all-points VOC 2010+ method so the
        # caller sees a single number that matches `compute_map1d`.
        prec = np.concatenate(([1.0], precision, [0.0]))
        rec = np.concatenate(([0.0], recall, [1.0]))
        for i in range(len(prec) - 2, -1, -1):
            prec[i] = max(prec[i], prec[i + 1])
        idx = np.where(rec[1:] != rec[:-1])[0]
        ap = float(np.sum((rec[idx + 1] - rec[idx]) * prec[idx + 1]))

        out[c] = {
            "recall": recall,
            "precision": precision,
            "scores": pred_scores.tolist(),
            "n_gt": int(n_gt),
            "ap": ap,
        }
    return out


def compute_confusion_at_threshold(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    score_thresh: float,
    iou_thresh: float = 0.5,
) -> np.ndarray:
    """``(K+1) × (K+1)`` confusion matrix with a background row/column.

    Semantics:
        ``M[g, p] = count(gt class == g  AND  matched pred class == p)``

    - Row index ``K`` (= ``num_classes``) is the **background** row:
      ``M[K, p]`` counts predictions of class ``p`` that did not match
      any GT (unmatched FPs, a.k.a. background hallucinations).
    - Column index ``K`` is the **missed** column: ``M[g, K]`` counts
      GTs of class ``g`` that were never claimed by a TP (false
      negatives).

    A match is defined as IoU ≥ ``iou_thresh`` between a prediction
    (score ≥ ``score_thresh``) and an unclaimed GT. Predictions are
    processed in descending score so high-confidence detections claim
    their best GT first — same convention as TIDE / VOC.
    """
    K = int(num_classes)
    M = np.zeros((K + 1, K + 1), dtype=np.int64)

    for preds_i, gts_i in zip(predictions, ground_truths):
        gt_boxes = [(int(c), float(l), float(r)) for c, l, r in gts_i]
        claimed = [False] * len(gt_boxes)

        filtered = [
            (float(s), int(c), float(l), float(r))
            for c, s, l, r in preds_i
            if float(s) >= float(score_thresh)
        ]
        filtered.sort(key=lambda row: -row[0])

        for _, pc, pl, pr in filtered:
            best_idx, best_iou = -1, 0.0
            for j, (gc, gl, gr) in enumerate(gt_boxes):
                if claimed[j]:
                    continue
                inter = max(0.0, min(pr, gr) - max(pl, gl))
                union = max(0.0, pr - pl) + max(0.0, gr - gl) - inter
                if union <= 0:
                    continue
                iou = inter / union
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            if best_idx >= 0 and best_iou >= iou_thresh:
                claimed[best_idx] = True
                true_cls = gt_boxes[best_idx][0]
                M[true_cls, pc] += 1
            else:
                # Unmatched prediction → background row.
                M[K, pc] += 1

        # Unclaimed GTs → missed column.
        for j, c in enumerate(claimed):
            if not c:
                M[gt_boxes[j][0], K] += 1

    return M


__all__ = [
    "compute_pr_curves_per_class",
    "compute_confusion_at_threshold",
]
