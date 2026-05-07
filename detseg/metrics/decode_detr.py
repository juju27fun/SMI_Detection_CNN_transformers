"""Decoding utilities for the DETR-1D head (set prediction, no NMS)."""

from __future__ import annotations

from typing import List, Tuple

import torch


def decode_detr_predictions(
    head_out: dict,
    input_length: int,
    num_classes: int,
    score_thresh: float = 0.05,
    max_per_signal: int = 100,
) -> List[List[Tuple[int, float, float, float]]]:
    """Convert DETR-1D head outputs to per-sample ``(class, score, left, right)``.

    The set-prediction design means no NMS is required: each query predicts
    one unique event. We simply drop queries whose argmax class is
    ``num_classes`` ("no object") or whose confidence falls below
    ``score_thresh``.
    """
    class_logits = head_out["class_logits"]  # (B, Q, K+1)
    boxes = head_out["boxes"]  # (B, Q, 2) = (cx_norm, w_norm)
    probs = class_logits.softmax(dim=-1)  # (B, Q, K+1)
    # Drop the no-object slot when choosing class + score.
    scores, cls_id = probs[..., :num_classes].max(dim=-1)  # (B, Q)
    B = probs.shape[0]

    out: List[List[Tuple[int, float, float, float]]] = []
    for b in range(B):
        mask = scores[b] > score_thresh
        if not mask.any():
            out.append([])
            continue
        sel_boxes = boxes[b, mask]  # (N, 2) normalised (cx, w)
        sel_scores = scores[b, mask]
        sel_cls = cls_id[b, mask]
        cx = sel_boxes[:, 0] * input_length
        w = sel_boxes[:, 1] * input_length
        left = (cx - w / 2).clamp(min=0.0, max=float(input_length))
        right = (cx + w / 2).clamp(min=0.0, max=float(input_length))
        rows = [
            (int(c.item()), float(s.item()), float(l.item()), float(r.item()))
            for c, s, l, r in zip(sel_cls, sel_scores, left, right)
        ]
        rows.sort(key=lambda row: row[1], reverse=True)
        if max_per_signal and len(rows) > max_per_signal:
            rows = rows[:max_per_signal]
        out.append(rows)
    return out
