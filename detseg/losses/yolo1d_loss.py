"""1D YOLO-style loss for interval detection.

Each backbone produces a feature map of shape `(B, C, L')` where `L' = L // s`
with `s` the backbone stride. The detection head is a `Conv1d(C, 1+nc+2, 1)`,
yielding logits of shape `(B, 1+nc+2, L')`.

Layout per cell:
    [0]            obj_logit
    [1 .. nc]      class logits
    [nc+1]         delta_cx_logit  (sigmoid -> [0, 1])
    [nc+2]         log_w           (linear)

Targets are encoded into a per-cell tensor of the same spatial size:
    obj_t      (B, L')        in {0, 1}
    cls_t      (B, L')        in {0..nc-1} (only valid where obj_t == 1)
    cx_t       (B, L')        in [0, 1]    (only valid where obj_t == 1)
    logw_t     (B, L')        in R         (only valid where obj_t == 1)
    cell_size  scalar         = stride (in input samples)

The loss combines:
    - BCE on objectness (with optional pos_weight to balance neg/pos cells)
    - CE  on class logits (positive cells only)
    - 1 - IoU1D between decoded box and target box (positive cells only)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EncodedTargets:
    obj: torch.Tensor       # (B, L')  float
    cls: torch.Tensor       # (B, L')  long
    cx:  torch.Tensor       # (B, L')  float in [0, 1]
    logw: torch.Tensor      # (B, L')  float
    pos_mask: torch.Tensor  # (B, L')  bool

    def to(self, device):
        return EncodedTargets(
            obj=self.obj.to(device),
            cls=self.cls.to(device),
            cx=self.cx.to(device),
            logw=self.logw.to(device),
            pos_mask=self.pos_mask.to(device),
        )


def encode_targets(
    targets: List[torch.Tensor],
    input_length: int,
    stride: int,
    num_cells: int,
) -> EncodedTargets:
    """Encode a batch of variable-length interval targets onto a 1D grid.

    Parameters
    ----------
    targets : list of (K_i, 3) tensors
        Each row is `[class_id, center_norm, width_norm]` (normalized to the
        input length, the same convention as the YOLO label files).
    input_length : int
        Length of the input signal in samples (e.g. 16384).
    stride : int
        Backbone downsampling factor (input samples per cell).
    num_cells : int
        Number of cells in the prediction grid (typically `input_length // stride`).
    """
    B = len(targets)
    obj = torch.zeros(B, num_cells, dtype=torch.float32)
    cls = torch.zeros(B, num_cells, dtype=torch.long)
    cx = torch.zeros(B, num_cells, dtype=torch.float32)
    logw = torch.zeros(B, num_cells, dtype=torch.float32)
    pos_mask = torch.zeros(B, num_cells, dtype=torch.bool)

    for b, tgt in enumerate(targets):
        if tgt.numel() == 0:
            continue
        for row in tgt:
            cid = int(row[0].item())
            cn = float(row[1].item())
            wn = float(row[2].item())
            if wn <= 0:
                continue
            center_abs = cn * input_length            # in samples
            width_abs = wn * input_length             # in samples
            g = int(center_abs // stride)
            if g < 0 or g >= num_cells:
                continue
            # If the cell already holds an event, keep the smaller one (rare).
            if pos_mask[b, g] and float(torch.exp(logw[b, g])) <= width_abs:
                continue
            delta = (center_abs - g * stride) / float(stride)
            obj[b, g] = 1.0
            cls[b, g] = cid
            cx[b, g] = max(0.0, min(1.0, delta))
            logw[b, g] = float(torch.log(torch.tensor(max(width_abs, 1.0))))
            pos_mask[b, g] = True

    return EncodedTargets(obj=obj, cls=cls, cx=cx, logw=logw, pos_mask=pos_mask)


def _iou_1d_decoded(
    pred_center: torch.Tensor,
    pred_width: torch.Tensor,
    gt_center: torch.Tensor,
    gt_width: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """1D IoU between two batches of decoded boxes (samples)."""
    p_left = pred_center - pred_width / 2.0
    p_right = pred_center + pred_width / 2.0
    g_left = gt_center - gt_width / 2.0
    g_right = gt_center + gt_width / 2.0
    inter = torch.clamp(torch.minimum(p_right, g_right) - torch.maximum(p_left, g_left), min=0.0)
    p_w = torch.clamp(p_right - p_left, min=0.0)
    g_w = torch.clamp(g_right - g_left, min=0.0)
    union = p_w + g_w - inter
    return inter / (union + eps)


class Yolo1DLoss(nn.Module):
    """Composite YOLO loss for 1D interval detection.

    Parameters
    ----------
    num_classes : int
    lambda_obj, lambda_cls, lambda_box : float
        Loss weights.
    pos_weight : float | None
        Optional positive-class weight for the BCE on objectness. If None,
        computed dynamically per batch as `neg_count / max(pos_count, 1)`.
        Pass a fixed value (e.g. 50.0) for stable training.
    """

    def __init__(
        self,
        num_classes: int,
        lambda_obj: float = 1.0,
        lambda_cls: float = 0.5,
        lambda_box: float = 5.0,
        pos_weight: float | None = None,
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls
        self.lambda_box = lambda_box
        self.pos_weight = pos_weight
        if class_weights is not None:
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
            if class_weights.numel() != num_classes:
                raise ValueError(
                    f"class_weights must have {num_classes} values, "
                    f"got {class_weights.numel()}"
                )
        self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        logits: torch.Tensor,           # (B, 1+nc+2, L')
        targets: List[torch.Tensor],    # list of (K_i, 3)
        input_length: int,
        stride: int,
        objectness_valid_mask: torch.Tensor | None = None,
    ):
        B, C, Lp = logits.shape
        expected_C = 1 + self.num_classes + 2
        if C != expected_C:
            raise ValueError(f"Expected {expected_C} channels, got {C}")

        encoded = encode_targets(targets, input_length, stride, num_cells=Lp)
        encoded = encoded.to(logits.device)

        obj_logit = logits[:, 0, :]                         # (B, L')
        cls_logit = logits[:, 1 : 1 + self.num_classes, :]  # (B, nc, L')
        cx_logit = logits[:, 1 + self.num_classes, :]       # (B, L')
        logw = logits[:, 2 + self.num_classes, :]           # (B, L')

        # ── Objectness ────────────────────────────────────────────────
        if objectness_valid_mask is None:
            valid_obj = torch.ones_like(encoded.pos_mask)
        else:
            valid_obj = torch.as_tensor(
                objectness_valid_mask, dtype=torch.bool, device=logits.device
            )
            if valid_obj.ndim == 1:
                if valid_obj.numel() != Lp:
                    raise ValueError(
                        f"objectness_valid_mask has {valid_obj.numel()} cells, expected {Lp}"
                    )
                valid_obj = valid_obj.unsqueeze(0).expand(B, -1)
            if valid_obj.shape != encoded.pos_mask.shape:
                raise ValueError(
                    "objectness_valid_mask must have shape "
                    f"({Lp},) or ({B}, {Lp}), got {tuple(valid_obj.shape)}"
                )
        masked_positive = encoded.pos_mask & ~valid_obj
        if masked_positive.any():
            raise ValueError(
                f"objectness_valid_mask hides {int(masked_positive.sum().item())} positive cells"
            )
        if not valid_obj.any():
            raise ValueError("objectness_valid_mask excludes every prediction cell")
        if self.pos_weight is None:
            n_pos = max(int((encoded.pos_mask & valid_obj).sum().item()), 1)
            n_neg = int((~encoded.pos_mask & valid_obj).sum().item())
            pw = torch.tensor(n_neg / n_pos, device=logits.device, dtype=logits.dtype)
        else:
            pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        obj_loss_all = F.binary_cross_entropy_with_logits(
            obj_logit, encoded.obj, pos_weight=pw, reduction="none"
        )
        obj_loss = obj_loss_all[valid_obj].mean()

        # ── Classification (positive cells only) ──────────────────────
        pos = encoded.pos_mask
        if pos.any():
            # Gather logits at positive positions: (Npos, nc)
            pos_idx = pos.nonzero(as_tuple=False)  # (Npos, 2) -> [b, l]
            pos_b = pos_idx[:, 0]
            pos_l = pos_idx[:, 1]
            cls_logit_pos = cls_logit[pos_b, :, pos_l]
            cls_target_pos = encoded.cls[pos_b, pos_l]
            cls_loss = F.cross_entropy(
                cls_logit_pos, cls_target_pos, weight=self.class_weights
            )

            # ── Box regression via 1D IoU ─────────────────────────────
            cx_pos = torch.sigmoid(cx_logit[pos_b, pos_l])           # [0,1]
            logw_pos = logw[pos_b, pos_l]
            pred_center = (pos_l.float() + cx_pos) * float(stride)   # samples
            pred_width = torch.exp(logw_pos.clamp(max=12.0))         # avoid overflow
            gt_center = (pos_l.float() + encoded.cx[pos_b, pos_l]) * float(stride)
            gt_width = torch.exp(encoded.logw[pos_b, pos_l])
            iou = _iou_1d_decoded(pred_center, pred_width, gt_center, gt_width)
            box_loss = (1.0 - iou).mean()
        else:
            cls_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
            box_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)

        total = (
            self.lambda_obj * obj_loss
            + self.lambda_cls * cls_loss
            + self.lambda_box * box_loss
        )
        parts = {
            "loss/total": float(total.detach().item()),
            "loss/obj": float(obj_loss.detach().item()),
            "loss/cls": float(cls_loss.detach().item()),
            "loss/box": float(box_loss.detach().item()),
            "n_pos_cells": int(encoded.pos_mask.sum().item()),
            "n_ignored_obj_cells": int((~valid_obj).sum().item()),
        }
        return total, parts
