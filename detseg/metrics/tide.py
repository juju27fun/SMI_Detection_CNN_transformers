"""TIDE-style error decomposition adapted to 1D detection.

Given a set of predictions and ground truths for a dataset, decompose every
prediction into exactly one of the following match types:

- ``TP`` — correct class, IoU above the main threshold (``main_iou``), and
  not a duplicate match of a GT already claimed by a higher-scoring TP.
- ``cls`` — the box is well localised (IoU >= ``main_iou`` against some GT)
  but the predicted class is wrong.
- ``loc`` — the predicted class matches the best-overlapping GT but the IoU
  falls in ``[bg_iou, main_iou)`` (localisation miss).
- ``dup`` — correct class, IoU >= ``main_iou``, but the GT it overlaps has
  already been matched by a higher-scoring prediction.
- ``bg`` — background / hallucination: IoU < ``bg_iou`` against every GT of
  every class.

For every prediction we also store the IoU (to the best-overlapping GT of
any class, for reporting) and the predicted / matched GT class IDs.
The helper ``compute_tide`` aggregates match counts per class and per
type; ``compute_tide_dap`` estimates the ``Delta AP`` each error family
costs by synthetically fixing that family and recomputing mAP.

Reference: Bolya et al., "TIDE: A General Toolbox for Identifying Object
Detection Errors" (ECCV 2020), adapted from 2D boxes to 1D intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from detseg.metrics.map1d import _ap_at_iou, _iou_1d


@dataclass(frozen=True)
class PredRecord:
    """Per-prediction match record used by TIDE."""

    img_id: int
    pred_class: int
    score: float
    left: float
    right: float
    match_type: str  # 'TP' | 'cls' | 'loc' | 'dup' | 'bg'
    best_iou: float  # iou against best overlapping GT of any class
    best_iou_class: int | None  # class of that best-overlapping GT, None if bg
    matched_gt_class: int | None  # class of the GT claimed as TP / dup, None otherwise
    matched_gt_idx: int | None


def _gather_gt_per_img_class(
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
) -> dict[tuple[int, int], np.ndarray]:
    """Return a dict (img_id, class) -> (M, 2) array of GT boxes."""
    out: dict[tuple[int, int], np.ndarray] = {}
    for img_id, gts in enumerate(ground_truths):
        for c in range(num_classes):
            boxes = [(l, r) for cid, l, r in gts if int(cid) == c]
            if boxes:
                out[(img_id, c)] = np.asarray(boxes, dtype=np.float64)
    return out


def classify_predictions(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    main_iou: float = 0.5,
    bg_iou: float = 0.1,
) -> List[PredRecord]:
    """Label every prediction with one of the five TIDE match types.

    Predictions are processed in descending score order so the TP/dup
    tie-break matches standard detection evaluation: the highest-scoring
    prediction that claims a GT wins; later ones become duplicates.
    """
    gt_per_img_class = _gather_gt_per_img_class(ground_truths, num_classes)
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in gt_per_img_class.items()}

    # Flatten predictions.
    flat: list[tuple[int, int, float, float, float]] = []
    for img_id, preds in enumerate(predictions):
        for cid, score, l, r in preds:
            flat.append((img_id, int(cid), float(score), float(l), float(r)))
    flat.sort(key=lambda row: row[2], reverse=True)

    records: List[PredRecord] = []

    for img_id, pred_class, score, l, r in flat:
        pred_box = np.asarray([[l, r]], dtype=np.float64)
        # Best IoU against GT of the predicted class.
        gt_same = gt_per_img_class.get((img_id, pred_class))
        if gt_same is not None and len(gt_same) > 0:
            ious_same = _iou_1d(pred_box, gt_same)[0]
            same_best_idx = int(np.argmax(ious_same))
            same_best_iou = float(ious_same[same_best_idx])
        else:
            same_best_idx = -1
            same_best_iou = 0.0

        # Best IoU against GT of ANY class (for bg vs cls / loc decisions).
        any_best_iou = same_best_iou
        any_best_class: int | None = pred_class if same_best_iou > 0 else None
        for c in range(num_classes):
            if c == pred_class:
                continue
            gt_c = gt_per_img_class.get((img_id, c))
            if gt_c is None or len(gt_c) == 0:
                continue
            iou_c = _iou_1d(pred_box, gt_c)[0]
            best_c = float(iou_c.max())
            if best_c > any_best_iou:
                any_best_iou = best_c
                any_best_class = c

        match_type: str
        matched_gt_class: int | None = None
        matched_gt_idx: int | None = None

        if same_best_iou >= main_iou:
            # Either TP or dup depending on whether the GT has already been
            # claimed by a higher-scoring prediction of the same class.
            if not matched[(img_id, pred_class)][same_best_idx]:
                matched[(img_id, pred_class)][same_best_idx] = True
                match_type = "TP"
            else:
                match_type = "dup"
            matched_gt_class = pred_class
            matched_gt_idx = same_best_idx
        elif any_best_iou >= main_iou:
            # Well-localised but wrong class.
            match_type = "cls"
        elif any_best_iou >= bg_iou and same_best_iou >= bg_iou:
            # Same-class GT nearby but IoU not enough — localisation error.
            match_type = "loc"
        elif any_best_iou >= bg_iou and same_best_iou < bg_iou:
            # Ambiguous: overlaps something but not of the same class and not
            # enough to call it a classification error. Treat as background.
            match_type = "bg"
        else:
            match_type = "bg"

        records.append(
            PredRecord(
                img_id=img_id,
                pred_class=pred_class,
                score=score,
                left=l,
                right=r,
                match_type=match_type,
                best_iou=any_best_iou,
                best_iou_class=any_best_class,
                matched_gt_class=matched_gt_class,
                matched_gt_idx=matched_gt_idx,
            )
        )

    return records


def summarize_tide(records: Sequence[PredRecord], num_classes: int) -> dict:
    """Aggregate match counts per class and overall.

    Returns
    -------
    dict with:
        ``counts`` : dict[str, int] — overall counts per match type.
        ``fractions`` : dict[str, float] — fraction over all predictions.
        ``per_class_counts`` : list[dict] — one dict per class indexed by
            predicted class.
        ``fn_total`` : int — total number of GT events (used to compute
            missed-event count = fn_total - #TP).
    """
    types = ("TP", "cls", "loc", "dup", "bg")
    counts = {t: 0 for t in types}
    per_class = [{t: 0 for t in types} for _ in range(num_classes)]
    for r in records:
        counts[r.match_type] += 1
        if 0 <= r.pred_class < num_classes:
            per_class[r.pred_class][r.match_type] += 1
    total_preds = sum(counts.values())
    fractions = {
        t: (counts[t] / total_preds if total_preds > 0 else 0.0) for t in types
    }
    return {
        "counts": counts,
        "fractions": fractions,
        "per_class_counts": per_class,
        "total_predictions": total_preds,
    }


def compute_tide(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    main_iou: float = 0.5,
    bg_iou: float = 0.1,
) -> dict:
    """One-shot helper: classify every prediction + aggregate counts.

    Also computes the missed-event count (``missed``) = total GT events -
    number of unique GTs claimed as TP.
    """
    records = classify_predictions(
        predictions, ground_truths, num_classes, main_iou=main_iou, bg_iou=bg_iou
    )
    summary = summarize_tide(records, num_classes)
    # Missed events: count GTs never claimed by a TP.
    claimed: set[tuple[int, int, int]] = set()
    for r in records:
        if r.match_type == "TP":
            claimed.add((r.img_id, r.matched_gt_class, r.matched_gt_idx))
    total_gt = sum(len(g) for g in ground_truths)
    summary["counts"]["missed"] = max(total_gt - len(claimed), 0)
    summary["total_ground_truths"] = total_gt
    summary["main_iou"] = main_iou
    summary["bg_iou"] = bg_iou
    summary["records"] = records
    return summary


def _mean_ap(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    iou_thresh: float,
) -> float:
    """Light wrapper over ``_ap_at_iou`` averaged over classes (with GT)."""
    aps: list[float] = []
    for c in range(num_classes):
        gt_per_img: dict[int, np.ndarray] = {}
        for img_id, gts in enumerate(ground_truths):
            boxes = [(l, r) for cid, l, r in gts if int(cid) == c]
            if boxes:
                gt_per_img[img_id] = np.asarray(boxes, dtype=np.float64)
        if not gt_per_img:
            continue
        p_boxes: list[list[float]] = []
        p_scores: list[float] = []
        p_img: list[int] = []
        for img_id, preds in enumerate(predictions):
            for cid, score, l, r in preds:
                if int(cid) == c:
                    p_boxes.append([l, r])
                    p_scores.append(score)
                    p_img.append(img_id)
        pb = np.asarray(p_boxes, dtype=np.float64) if p_boxes else np.zeros((0, 2))
        ps = np.asarray(p_scores, dtype=np.float64)
        pi = np.asarray(p_img, dtype=np.int64)
        aps.append(_ap_at_iou(pb, ps, pi, gt_per_img, iou_thresh))
    return float(np.mean(aps)) if aps else 0.0


def compute_tide_dap(
    predictions: Sequence[Sequence[Tuple[int, float, float, float]]],
    ground_truths: Sequence[Sequence[Tuple[int, float, float]]],
    num_classes: int,
    iou_thresh: float = 0.5,
    bg_iou: float = 0.1,
) -> dict:
    """``Delta AP`` per error family — the AP gain obtained if that family
    were fully corrected (the other error types left untouched).

    For each error type ``e in {cls, loc, dup, bg}`` we rewrite the
    predictions by 'fixing' the mistakes of that type, then recompute mAP.
    ``Delta AP_e = mAP(fixed_e) - mAP(baseline)``.

    Fixing rules (mirroring the 2D TIDE paper):
      - ``cls``: reassign the predicted class to the class of the best-
        overlapping GT (the localisation is already correct).
      - ``loc``: snap the prediction to the best-overlapping same-class GT
        (perfect localisation).
      - ``dup``: drop the prediction entirely (a duplicate adds no
        precision).
      - ``bg``: drop the prediction entirely.

    Missed events (``fn``) are not addressable from the prediction side —
    their impact is the remaining gap between the best Delta-AP-corrected mAP
    and 1.0, which we expose as ``DeltaAP_fn``.
    """
    records = classify_predictions(
        predictions, ground_truths, num_classes,
        main_iou=iou_thresh, bg_iou=bg_iou,
    )

    baseline = _mean_ap(predictions, ground_truths, num_classes, iou_thresh)

    # Index records by (img_id, score, class, l, r) for quick lookup.
    def _rebuild(fix: str) -> list[list[tuple[int, float, float, float]]]:
        new_preds: list[list[tuple[int, float, float, float]]] = [[] for _ in predictions]
        gt_map = _gather_gt_per_img_class(ground_truths, num_classes)
        for r in records:
            if r.match_type == fix:
                if fix == "cls":
                    # Reassign predicted class to the best-overlapping GT class.
                    new_cls = r.best_iou_class if r.best_iou_class is not None else r.pred_class
                    new_preds[r.img_id].append(
                        (int(new_cls), r.score, r.left, r.right)
                    )
                elif fix == "loc":
                    # Snap the box to the best same-class GT.
                    gt_same = gt_map.get((r.img_id, r.pred_class))
                    if gt_same is None or len(gt_same) == 0:
                        # Fallback: drop.
                        continue
                    ious = _iou_1d(
                        np.asarray([[r.left, r.right]], dtype=np.float64),
                        gt_same,
                    )[0]
                    best = int(np.argmax(ious))
                    new_l, new_r = float(gt_same[best, 0]), float(gt_same[best, 1])
                    new_preds[r.img_id].append((r.pred_class, r.score, new_l, new_r))
                elif fix in ("dup", "bg"):
                    pass  # drop
                else:
                    new_preds[r.img_id].append((r.pred_class, r.score, r.left, r.right))
            else:
                new_preds[r.img_id].append((r.pred_class, r.score, r.left, r.right))
        return new_preds

    deltas: dict[str, float] = {"baseline": baseline}
    for err in ("cls", "loc", "dup", "bg"):
        fixed_preds = _rebuild(err)
        fixed_map = _mean_ap(fixed_preds, ground_truths, num_classes, iou_thresh)
        deltas[f"DeltaAP_{err}"] = float(fixed_map - baseline)

    # Missed-event impact: what remains after all prediction-side fixes are
    # applied together. We build a prediction set with every TP preserved
    # and every error family fixed / dropped, then recompute mAP.
    all_fixed: list[list[tuple[int, float, float, float]]] = [[] for _ in predictions]
    gt_map_full = _gather_gt_per_img_class(ground_truths, num_classes)
    for r in records:
        if r.match_type == "TP":
            all_fixed[r.img_id].append((r.pred_class, r.score, r.left, r.right))
        elif r.match_type == "cls":
            new_cls = r.best_iou_class if r.best_iou_class is not None else r.pred_class
            all_fixed[r.img_id].append((int(new_cls), r.score, r.left, r.right))
        elif r.match_type == "loc":
            gt_same = gt_map_full.get((r.img_id, r.pred_class))
            if gt_same is not None and len(gt_same) > 0:
                ious = _iou_1d(
                    np.asarray([[r.left, r.right]], dtype=np.float64),
                    gt_same,
                )[0]
                best = int(np.argmax(ious))
                all_fixed[r.img_id].append(
                    (r.pred_class, r.score, float(gt_same[best, 0]), float(gt_same[best, 1]))
                )
        # drop dup / bg
    map_all_fixed = _mean_ap(all_fixed, ground_truths, num_classes, iou_thresh)
    deltas["DeltaAP_fn"] = float(1.0 - map_all_fixed)
    deltas["mAP_all_fixed"] = float(map_all_fixed)
    return deltas
