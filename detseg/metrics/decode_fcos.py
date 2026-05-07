"""Decoding utilities for the FCOS-1D head.

Turns the dict of per-level head outputs into a per-signal list of
``(class_id, score, left, right)`` tuples, via:

  1. Per point: ``score = sqrt(sigmoid(cls) * sigmoid(centerness))`` (per-class),
  2. Confidence thresholding per class per level,
  3. Left/right reconstruction from point coordinate + regressed distances,
  4. Greedy 1D NMS across all levels (per-class), clamp to signal bounds.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from detseg.metrics.decode import nms_1d


def decode_fcos_predictions(
    head_out: dict,
    strides: Sequence[int],
    input_length: int,
    num_classes: int,
    score_thresh: float = 0.05,
    nms_iou: float = 0.5,
    max_per_signal: int = 100,
    topk_per_level: int = 500,
) -> List[List[Tuple[int, float, float, float]]]:
    """Decode FCOS head outputs to intervals.

    Parameters
    ----------
    head_out : dict
        Output of ``FCOS1DHead.forward``. Contains keys ``cls_logits``,
        ``bbox_preds``, ``centernesses`` — each a list of per-level tensors.
    strides : sequence of int
        Stride of each pyramid level (aligned with the head output lists).
    input_length : int
        Length of the input signal in samples. Used to clamp the boxes.
    num_classes : int
    score_thresh : float
        Minimum combined score (sqrt(cls * ctr)) to keep a point.
    nms_iou : float
    max_per_signal : int
    topk_per_level : int
        Cap on points kept per level before NMS (avoids pathological slowness
        when scores are poorly calibrated early in training).
    """
    cls_logits = head_out["cls_logits"]
    bbox_preds = head_out["bbox_preds"]
    ctr_preds = head_out["centernesses"]
    if not cls_logits:
        return []
    device = cls_logits[0].device
    B = cls_logits[0].shape[0]
    out: List[List[Tuple[int, float, float, float]]] = []

    per_batch_collected: list[list[tuple]] = [[] for _ in range(B)]

    for lvl, stride in enumerate(strides):
        cls_lvl = torch.sigmoid(cls_logits[lvl])  # (B, nc, L)
        reg_lvl = bbox_preds[lvl]  # (B, 2, L)
        ctr_lvl = torch.sigmoid(ctr_preds[lvl]).squeeze(1)  # (B, L)

        _, _, L = cls_lvl.shape
        coords = (torch.arange(L, device=device, dtype=torch.float32) + 0.5) * float(stride)

        # score per class per point
        score = cls_lvl * ctr_lvl.unsqueeze(1)  # (B, nc, L)
        score = torch.sqrt(score.clamp(min=0))

        for b in range(B):
            score_b = score[b]  # (nc, L)
            cls_score, cls_id = score_b.max(dim=0)  # (L,)
            reg_b = reg_lvl[b]  # (2, L)
            mask = cls_score > score_thresh
            if not mask.any():
                continue
            if int(mask.sum()) > topk_per_level:
                # keep top-k by score
                topk = torch.topk(cls_score, k=topk_per_level)
                idx = topk.indices
            else:
                idx = torch.nonzero(mask, as_tuple=False).flatten()
            l_dist = reg_b[0, idx]
            r_dist = reg_b[1, idx]
            pts = coords[idx]
            left = (pts - l_dist).clamp(min=0.0, max=float(input_length))
            right = (pts + r_dist).clamp(min=0.0, max=float(input_length))
            sc = cls_score[idx]
            cd = cls_id[idx]
            # accumulate (cls, score, left, right)
            for c, s, l, r in zip(cd.tolist(), sc.tolist(), left.tolist(), right.tolist()):
                per_batch_collected[b].append((int(c), float(s), float(l), float(r)))

    for b in range(B):
        rows = per_batch_collected[b]
        if not rows:
            out.append([])
            continue
        # Per-class NMS then concat.
        keep_rows: list[tuple] = []
        by_cls: dict[int, list[tuple]] = {}
        for row in rows:
            by_cls.setdefault(row[0], []).append(row)
        for cls_id, grp in by_cls.items():
            boxes = torch.tensor([[r[2], r[3]] for r in grp], device=device)
            scores = torch.tensor([r[1] for r in grp], device=device)
            keep = nms_1d(boxes, scores, iou_threshold=nms_iou)
            keep_rows.extend(grp[i] for i in keep.tolist())
        # Truncate to max_per_signal by score
        keep_rows.sort(key=lambda r: r[1], reverse=True)
        if max_per_signal:
            keep_rows = keep_rows[:max_per_signal]
        out.append(keep_rows)
    return out
