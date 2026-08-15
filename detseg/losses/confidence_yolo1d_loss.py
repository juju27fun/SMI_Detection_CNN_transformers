"""Confidence-weighted YOLO loss with presence-only supervision support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from detseg.data.confidence_detection import ConfidenceTarget
from detseg.losses.yolo1d_loss import _iou_1d_decoded


@dataclass
class EncodedConfidenceTargets:
    obj: torch.Tensor
    cls: torch.Tensor
    cx: torch.Tensor
    logw: torch.Tensor
    pos_mask: torch.Tensor
    weights: torch.Tensor
    valid_obj: torch.Tensor

    def to(self, device: torch.device | str) -> "EncodedConfidenceTargets":
        values = (self.obj, self.cls, self.cx, self.logw, self.pos_mask, self.weights, self.valid_obj)
        return EncodedConfidenceTargets(*[value.to(device) for value in values])


def encode_confidence_targets(
    targets: Sequence[ConfidenceTarget], input_length: int, stride: int, num_cells: int,
) -> EncodedConfidenceTargets:
    batch = len(targets)
    obj = torch.zeros(batch, num_cells)
    cls = torch.zeros(batch, num_cells, dtype=torch.long)
    cx = torch.zeros(batch, num_cells)
    logw = torch.zeros(batch, num_cells)
    pos = torch.zeros(batch, num_cells, dtype=torch.bool)
    weights = torch.zeros(batch, num_cells, 4)
    valid_obj = torch.zeros(batch, num_cells, dtype=torch.bool)
    for batch_index, item in enumerate(targets):
        if item.targets.shape[0] != item.weights.shape[0] or item.weights.shape[1:] != (4,):
            raise ValueError("confidence target and weight rows must align")
        if item.objectness_policy == "all_cells_negative":
            valid_obj[batch_index] = True
        elif item.objectness_policy != "positive_cells_only":
            raise ValueError(f"unsupported objectness policy: {item.objectness_policy}")
        for cell in range(num_cells):
            left, right = cell * stride, (cell + 1) * stride
            if any(left < end and right > start for start, end in item.ignored_intervals):
                valid_obj[batch_index, cell] = False
        for row, row_weights in zip(item.targets, item.weights):
            if float(row_weights[0]) <= 0:
                continue
            class_id, center_norm, width_norm = int(row[0]), float(row[1]), float(row[2])
            center, width = center_norm * input_length, max(width_norm * input_length, 1.0)
            cell = int(center // stride)
            if cell < 0 or cell >= num_cells:
                continue
            if pos[batch_index, cell] and float(torch.exp(logw[batch_index, cell])) <= width:
                continue
            obj[batch_index, cell] = 1.0
            cls[batch_index, cell] = class_id
            cx[batch_index, cell] = max(0.0, min(1.0, (center - cell * stride) / stride))
            logw[batch_index, cell] = torch.log(torch.tensor(width))
            pos[batch_index, cell] = True
            weights[batch_index, cell] = row_weights
            valid_obj[batch_index, cell] = True
    if not valid_obj.any():
        raise ValueError("confidence batch contains no supervised cells")
    return EncodedConfidenceTargets(obj, cls, cx, logw, pos, weights, valid_obj)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    denominator = weights.sum()
    return values.new_zeros(()) if float(denominator.detach()) <= 0 else (values * weights).sum() / denominator


class ConfidenceYolo1DLoss(nn.Module):
    """YOLO loss whose four components have independent event weights."""

    def __init__(
        self, num_classes: int, *, lambda_obj: float = 1.0,
        lambda_cls: float = 0.5, lambda_center: float = 1.0,
        lambda_box: float = 5.0, pos_weight: float | None = None,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_classes, self.lambda_obj, self.lambda_cls = num_classes, lambda_obj, lambda_cls
        self.lambda_center, self.lambda_box, self.pos_weight = lambda_center, lambda_box, pos_weight
        if class_weights is not None and len(class_weights) != num_classes:
            raise ValueError("class_weights length differs from num_classes")
        self.register_buffer("class_weights", class_weights)

    def forward(
        self, logits: torch.Tensor, targets: Sequence[ConfidenceTarget],
        input_length: int, stride: int,
    ) -> tuple[torch.Tensor, dict[str, float | int]]:
        batch, channels, cells = logits.shape
        if channels != 1 + self.num_classes + 2 or batch != len(targets):
            raise ValueError("logit shape differs from confidence target batch")
        encoded = encode_confidence_targets(targets, input_length, stride, cells).to(logits.device)
        obj_logit, cls_logit = logits[:, 0], logits[:, 1 : 1 + self.num_classes]
        cx_logit, logw = logits[:, 1 + self.num_classes], logits[:, 2 + self.num_classes]
        if self.pos_weight is None:
            n_pos = max(int((encoded.pos_mask & encoded.valid_obj).sum()), 1)
            n_neg = int((~encoded.pos_mask & encoded.valid_obj).sum())
            positive_weight = torch.tensor(n_neg / n_pos, device=logits.device, dtype=logits.dtype)
        else:
            positive_weight = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        obj_values = F.binary_cross_entropy_with_logits(
            obj_logit, encoded.obj, pos_weight=positive_weight, reduction="none"
        )
        obj_weights = encoded.valid_obj.to(logits.dtype)
        obj_weights[encoded.pos_mask] *= encoded.weights[..., 0][encoded.pos_mask]
        obj_loss = _weighted_mean(obj_values, obj_weights)
        pos_index = encoded.pos_mask.nonzero(as_tuple=False)
        if len(pos_index):
            b, cell = pos_index[:, 0], pos_index[:, 1]
            cls_values = F.cross_entropy(
                cls_logit[b, :, cell], encoded.cls[b, cell], weight=self.class_weights, reduction="none",
            )
            cls_loss = _weighted_mean(cls_values, encoded.weights[b, cell, 1])
            cx_pred = torch.sigmoid(cx_logit[b, cell])
            center_loss = _weighted_mean(
                F.smooth_l1_loss(cx_pred, encoded.cx[b, cell], reduction="none"),
                encoded.weights[b, cell, 2],
            )
            pred_center = (cell.to(logits.dtype) + cx_pred) * stride
            pred_width = torch.exp(logw[b, cell].clamp(max=12.0))
            gt_center = (cell.to(logits.dtype) + encoded.cx[b, cell]) * stride
            gt_width = torch.exp(encoded.logw[b, cell])
            box_loss = _weighted_mean(
                1.0 - _iou_1d_decoded(pred_center, pred_width, gt_center, gt_width),
                encoded.weights[b, cell, 3],
            )
        else:
            cls_loss = center_loss = box_loss = logits.new_zeros(())
        total = self.lambda_obj * obj_loss + self.lambda_cls * cls_loss + self.lambda_center * center_loss + self.lambda_box * box_loss
        return total, {
            "loss/total": float(total.detach()), "loss/obj": float(obj_loss.detach()),
            "loss/cls": float(cls_loss.detach()), "loss/center": float(center_loss.detach()),
            "loss/box": float(box_loss.detach()), "n_pos_cells": int(encoded.pos_mask.sum()),
            "n_ignored_obj_cells": int((~encoded.valid_obj).sum()),
        }
