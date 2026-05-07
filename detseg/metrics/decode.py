"""Decoding utilities: turn YOLO-1D head logits into a list of intervals."""

from __future__ import annotations

from typing import List, Tuple

import torch


def iou_1d(box_a: torch.Tensor, box_b: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Pairwise 1D IoU between two sets of boxes (each `(N, 2)` = [left, right])."""
    a_left = box_a[:, 0:1]
    a_right = box_a[:, 1:2]
    b_left = box_b[:, 0:1].T
    b_right = box_b[:, 1:2].T
    inter = torch.clamp(torch.minimum(a_right, b_right) - torch.maximum(a_left, b_left), min=0.0)
    area_a = torch.clamp(a_right - a_left, min=0.0)
    area_b = torch.clamp(b_right - b_left, min=0.0)
    union = area_a + area_b - inter
    return inter / (union + eps)


def nms_1d(
    boxes: torch.Tensor,    # (N, 2) = [left, right]
    scores: torch.Tensor,   # (N,)
    iou_threshold: float = 0.5,
) -> torch.Tensor:
    """Greedy NMS in 1D. Returns indices of kept boxes (sorted by score desc)."""
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = iou_1d(boxes[i:i + 1], boxes[rest]).squeeze(0)
        order = rest[ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def decode_predictions(
    logits: torch.Tensor,        # (B, 1+nc+2, L')
    input_length: int,
    stride: int,
    num_classes: int,
    score_thresh: float = 0.3,
    nms_iou: float = 0.5,
    max_per_signal: int = 50,
) -> List[List[Tuple[int, float, float, float]]]:
    """Convert raw head logits to a per-signal list of `(class_id, score, left, right)` boxes.

    Coordinates are in **input samples** (not normalized). Apply `score_thresh`
    to objectness * max-class-prob, then 1D NMS.
    """
    B, C, Lp = logits.shape
    expected_C = 1 + num_classes + 2
    if C != expected_C:
        raise ValueError(f"Expected {expected_C} channels, got {C}")

    obj_prob = torch.sigmoid(logits[:, 0, :])                                # (B, L')
    cls_prob = torch.softmax(logits[:, 1:1 + num_classes, :], dim=1)         # (B, nc, L')
    cls_score, cls_id = cls_prob.max(dim=1)                                  # (B, L')
    score = obj_prob * cls_score                                             # (B, L')
    cx_norm = torch.sigmoid(logits[:, 1 + num_classes, :])                   # (B, L')
    logw = logits[:, 2 + num_classes, :]                                     # (B, L')

    cell_idx = torch.arange(Lp, device=logits.device).float()
    centers = (cell_idx.unsqueeze(0) + cx_norm) * float(stride)              # (B, L')
    widths = torch.exp(logw.clamp(max=12.0))                                 # (B, L')
    lefts = centers - widths / 2.0
    rights = centers + widths / 2.0
    # Clamp to signal bounds
    lefts = lefts.clamp(min=0.0, max=float(input_length))
    rights = rights.clamp(min=0.0, max=float(input_length))

    out: List[List[Tuple[int, float, float, float]]] = []
    for b in range(B):
        sb = score[b]                                  # (L',)
        keep_mask = sb > score_thresh
        if not keep_mask.any():
            out.append([])
            continue
        boxes_b = torch.stack([lefts[b][keep_mask], rights[b][keep_mask]], dim=1)
        scores_b = sb[keep_mask]
        cls_b = cls_id[b][keep_mask]

        keep_idx = nms_1d(boxes_b, scores_b, iou_threshold=nms_iou)
        if max_per_signal and len(keep_idx) > max_per_signal:
            keep_idx = keep_idx[:max_per_signal]
        kept_boxes = boxes_b[keep_idx]
        kept_scores = scores_b[keep_idx]
        kept_cls = cls_b[keep_idx]

        out.append([
            (int(c.item()), float(s.item()), float(l.item()), float(r.item()))
            for c, s, l, r in zip(kept_cls, kept_scores, kept_boxes[:, 0], kept_boxes[:, 1])
        ])
    return out
