"""Hungarian bipartite matcher for DETR-style set prediction in 1D.

Given per-query predicted class logits and intervals, and the
ground-truth events for each sample, find the lowest-cost one-to-one
assignment between predictions and ground truths using the Hungarian
algorithm. The unmatched predictions become negatives (class =
``num_classes`` = "no object").

Cost (mirrors 2D DETR):
    cost = lambda_cls * (-prob[pred_class=gt_class])
         + lambda_l1  * L1(pred_box, gt_box)
         + lambda_giou * (1 - iou_1d(pred_box, gt_box))

Boxes are expressed as normalised ``(cx, w)`` pairs in ``[0, 1]`` — the same
parameterisation used throughout the YOLO dataset.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _iou_1d_cxw(
    a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Pairwise 1D IoU between two ``(N/M, 2)=(cx, w)`` tensors."""
    a_l = a[:, 0:1] - a[:, 1:2] / 2
    a_r = a[:, 0:1] + a[:, 1:2] / 2
    b_l = (b[:, 0:1] - b[:, 1:2] / 2).T
    b_r = (b[:, 0:1] + b[:, 1:2] / 2).T
    inter = torch.clamp(torch.minimum(a_r, b_r) - torch.maximum(a_l, b_l), min=0.0)
    area_a = torch.clamp(a_r - a_l, min=0.0)
    area_b = torch.clamp(b_r - b_l, min=0.0)
    union = area_a + area_b - inter
    return inter / (union + eps)


class HungarianMatcher1D:
    """Computes the optimal one-to-one assignment per sample.

    Parameters
    ----------
    lambda_cls, lambda_l1, lambda_giou : float
        Cost weights.
    """

    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_l1: float = 5.0,
        lambda_giou: float = 2.0,
    ) -> None:
        self.lambda_cls = lambda_cls
        self.lambda_l1 = lambda_l1
        self.lambda_giou = lambda_giou

    @torch.no_grad()
    def __call__(
        self,
        pred_class_logits: torch.Tensor,  # (B, Q, K+1)
        pred_boxes: torch.Tensor,  # (B, Q, 2) normalised (cx, w)
        targets: List[torch.Tensor],  # list of (N_i, 3): cls, cx_norm, w_norm
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Return a list of (pred_idx, gt_idx) tuples, one per sample.

        ``pred_idx`` : long tensor of size ``N_i`` picking the queries
            assigned to each GT.
        ``gt_idx``   : long tensor of size ``N_i`` giving the GT order
            (normally ``arange(N_i)``).
        """
        B, Q, _ = pred_class_logits.shape
        probs = pred_class_logits.softmax(dim=-1)  # (B, Q, K+1)
        out: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for b in range(B):
            tgt = targets[b]
            if tgt.numel() == 0:
                out.append(
                    (
                        torch.zeros(0, dtype=torch.long, device=pred_boxes.device),
                        torch.zeros(0, dtype=torch.long, device=pred_boxes.device),
                    )
                )
                continue
            tgt_cls = tgt[:, 0].long().to(pred_boxes.device)
            tgt_box = tgt[:, 1:3].to(pred_boxes.device)  # (N, 2) = (cx, w)
            N = tgt_cls.shape[0]

            # cls cost: -prob[gt_cls] of each query, shape (Q, N)
            cost_cls = -probs[b, :, tgt_cls]  # (Q, N)
            # L1 cost on (cx, w): (Q, N)
            diffs = pred_boxes[b].unsqueeze(1) - tgt_box.unsqueeze(0)  # (Q, N, 2)
            cost_l1 = diffs.abs().sum(dim=-1)
            # GIoU cost (for 1D we use plain IoU — GIoU reduces to IoU when
            # the enclosing box is the union extent).
            iou = _iou_1d_cxw(pred_boxes[b], tgt_box)  # (Q, N)
            cost_giou = 1.0 - iou

            C = (
                self.lambda_cls * cost_cls
                + self.lambda_l1 * cost_l1
                + self.lambda_giou * cost_giou
            )
            C_np = C.detach().cpu().numpy()
            row, col = linear_sum_assignment(C_np)
            out.append(
                (
                    torch.as_tensor(row, dtype=torch.long, device=pred_boxes.device),
                    torch.as_tensor(col, dtype=torch.long, device=pred_boxes.device),
                )
            )
        return out
