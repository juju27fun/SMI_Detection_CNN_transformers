"""DETR-1D set-prediction loss.

Given the model output (``class_logits``, ``boxes``) and the list of per-
sample targets, the loss:

  1. Runs the Hungarian matcher to pair each GT with exactly one query.
  2. Computes:
       - cross-entropy classification loss over every query (matched queries
         target their GT class, unmatched queries target ``num_classes`` =
         "no object"), with a down-weight ``no_object_weight`` on the
         background class;
       - L1 loss on ``(cx, w)`` for matched queries only;
       - IoU loss (1 - 1D IoU) on the same matched queries.

Losses are averaged over the number of matched queries (clamped to >= 1).
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from detseg.models.detectors.hungarian_matcher import HungarianMatcher1D, _iou_1d_cxw


class DETR1DLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        lambda_cls: float = 1.0,
        lambda_l1: float = 5.0,
        lambda_giou: float = 2.0,
        no_object_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.matcher = HungarianMatcher1D(
            lambda_cls=lambda_cls, lambda_l1=lambda_l1, lambda_giou=lambda_giou
        )
        self.lambda_cls = lambda_cls
        self.lambda_l1 = lambda_l1
        self.lambda_giou = lambda_giou
        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = no_object_weight
        self.register_buffer("empty_weight", empty_weight)

    def forward(
        self,
        head_out: dict,
        targets: List[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        class_logits = head_out["class_logits"]  # (B, Q, K+1)
        boxes = head_out["boxes"]  # (B, Q, 2) (cx, w)
        B, Q, _ = class_logits.shape
        device = class_logits.device

        indices = self.matcher(class_logits, boxes, targets)

        # Build full classification targets (Q for every query, per sample).
        tgt_cls = torch.full(
            (B, Q), self.num_classes, dtype=torch.long, device=device
        )
        all_pred_boxes: list[torch.Tensor] = []
        all_tgt_boxes: list[torch.Tensor] = []
        for b in range(B):
            pred_idx, gt_idx = indices[b]
            if pred_idx.numel() == 0:
                continue
            tgt_b = targets[b].to(device)
            tgt_cls[b, pred_idx] = tgt_b[gt_idx, 0].long()
            all_pred_boxes.append(boxes[b, pred_idx])
            all_tgt_boxes.append(tgt_b[gt_idx, 1:3])

        cls_loss = F.cross_entropy(
            class_logits.reshape(-1, self.num_classes + 1),
            tgt_cls.reshape(-1),
            weight=self.empty_weight,
            reduction="mean",
        )

        if all_pred_boxes:
            pb = torch.cat(all_pred_boxes, dim=0)
            tb = torch.cat(all_tgt_boxes, dim=0)
            l1 = F.l1_loss(pb, tb, reduction="mean")
            iou = _iou_1d_cxw(pb, tb).diagonal()
            giou = (1.0 - iou).mean()
        else:
            l1 = class_logits.new_zeros(())
            giou = class_logits.new_zeros(())

        total = self.lambda_cls * cls_loss + self.lambda_l1 * l1 + self.lambda_giou * giou
        parts = {
            "loss/total": float(total.detach()),
            "loss/cls": float(cls_loss.detach()),
            "loss/l1": float(l1.detach()),
            "loss/giou": float(giou.detach()),
            "n_matched": float(sum(p.numel() for p, _ in indices)),
        }
        return total, parts
