"""FCOS-1D training loss.

Per-level target assignment:
  1. Generate the point coordinates of each pyramid level by
     ``coords[i] = (arange(L_i) + 0.5) * strides[i]`` (points sit at the
     centre of each cell).
  2. For every ground-truth event (class, left, right) a point is a
     **positive** for that level if (a) it falls inside ``(left, right)`` and
     (b) the max of its ``(l, r)`` distances falls within the level's
     regression range ``regress_ranges[i]``.
  3. If multiple GTs match the same point, the one with the smallest area
     (= interval width in 1D) wins — matches the 2D FCOS tie-break.

Loss components (summed):
  - ``cls_loss``: sigmoid focal loss over ``num_classes`` binary tasks.
    Normalised by the number of foreground points (clamped to >= 1).
  - ``bbox_loss``: IoU loss on ``(l, r)`` distances, positives only.
  - ``ctr_loss``: BCE-with-logits on centerness target
    ``sqrt(min(l, r) / max(l, r))``, positives only.
  - optional ``scale_ord_loss``: margin regularization on known-class
    positive classification logits, encouraging ordered scale separation.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        a_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = a_t * loss
    return loss


def _iou_loss_1d(
    pred_lr: torch.Tensor,
    target_lr: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """IoU loss on 1D ``(l, r)`` distances. Shapes: ``(N, 2)``."""
    pl, pr = pred_lr[:, 0], pred_lr[:, 1]
    tl, tr = target_lr[:, 0], target_lr[:, 1]
    intersect = torch.minimum(pl, tl) + torch.minimum(pr, tr)
    union = (pl + pr) + (tl + tr) - intersect
    iou = intersect / union.clamp(min=eps)
    return -torch.log(iou.clamp(min=eps))


def _centerness_target(lr: torch.Tensor) -> torch.Tensor:
    """Centerness in 1D: ``sqrt(min(l, r) / max(l, r))``."""
    l, r = lr[:, 0], lr[:, 1]
    lo = torch.minimum(l, r)
    hi = torch.maximum(l, r).clamp(min=1e-6)
    return torch.sqrt(lo / hi)


class FCOS1DLoss(nn.Module):
    """FCOS-1D loss + per-level target assignment.

    Parameters
    ----------
    num_classes : int
    strides : tuple[int, ...]
        Cumulative strides of each pyramid level (same values as the
        backbone).
    regress_ranges : tuple[tuple[float, float], ...]
        Per-level regression range ``(min, max)`` on the max of
        ``(l, r)``. Must have the same length as ``strides``. A good
        default for strides ``(8, 16, 32)`` is
        ``((0, 64), (64, 128), (128, 1e8))``.
    alpha, gamma : focal loss hyperparameters.
    lambda_cls, lambda_bbox, lambda_ctr : loss weights.
    """

    def __init__(
        self,
        num_classes: int,
        strides: Iterable[int],
        regress_ranges: Iterable[tuple[float, float]] | None = None,
        range_multipliers: tuple[float, ...] | None = None,
        alpha: float = 0.25,
        gamma: float = 2.0,
        lambda_cls: float = 1.0,
        lambda_bbox: float = 1.0,
        lambda_ctr: float = 1.0,
        class_weights: Iterable[float] | None = None,
        lambda_scale_ord: float = 0.0,
        scale_ord_margin: float = 0.5,
        scale_ord_class_weights: Iterable[float] | None = None,
        long_bbox_loss_weight: float = 1.0,
        long_bbox_min_width: float = 0.50,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = tuple(int(s) for s in strides)
        s_last = self.strides[-1]
        if regress_ranges is None:
            # Data-scaled defaults: boundaries are multiples of the coarsest
            # stride. For our particle dataset (event widths ~200-3000
            # samples at L=16384, stride_last=32) the tuple (0, 32, 64, ∞)
            # of multipliers → ranges (0, 1024), (1024, 2048), (2048, ∞)
            # spreads events across all three levels. The standard 2D-FCOS
            # defaults (multipliers ~2, 4, 8) are calibrated for small COCO
            # objects (~64 px) and push every event of width > 128 samples
            # into the deepest level — defeating the multi-scale design.
            # Override via ``range_multipliers`` or ``regress_ranges``.
            if range_multipliers is None:
                if len(self.strides) == 3:
                    mults = (32.0, 64.0)
                else:
                    # Geometric series, 2x per level, starting at 8.
                    mults = tuple(8.0 * (2 ** i) for i in range(len(self.strides) - 1))
            else:
                mults = tuple(float(m) for m in range_multipliers)
            if len(mults) != len(self.strides) - 1:
                raise ValueError(
                    "range_multipliers must have length len(strides) - 1"
                )
            edges = [0.0] + [s_last * m for m in mults] + [1e8]
            regress_ranges = tuple((edges[i], edges[i + 1]) for i in range(len(self.strides)))
        self.regress_ranges = tuple(tuple(r) for r in regress_ranges)
        if len(self.regress_ranges) != len(self.strides):
            raise ValueError("regress_ranges and strides must have same length")
        self.alpha = alpha
        self.gamma = gamma
        self.lambda_cls = lambda_cls
        self.lambda_bbox = lambda_bbox
        self.lambda_ctr = lambda_ctr
        self.lambda_scale_ord = float(lambda_scale_ord)
        self.scale_ord_margin = float(scale_ord_margin)
        self.long_bbox_loss_weight = float(long_bbox_loss_weight)
        self.long_bbox_min_width = float(long_bbox_min_width)
        if self.long_bbox_loss_weight <= 0:
            raise ValueError("long_bbox_loss_weight must be positive")
        if not 0 <= self.long_bbox_min_width <= 1:
            raise ValueError("long_bbox_min_width must be a normalized width in [0, 1]")
        if class_weights is None:
            self.register_buffer("class_weights", torch.ones(self.num_classes), persistent=False)
        else:
            weights = torch.tensor([float(w) for w in class_weights], dtype=torch.float32)
            if weights.numel() != self.num_classes:
                raise ValueError(
                    f"class_weights must have {self.num_classes} values, got {weights.numel()}"
                )
            self.register_buffer("class_weights", weights, persistent=False)
        if scale_ord_class_weights is None:
            self.register_buffer(
                "scale_ord_class_weights",
                torch.ones(self.num_classes),
                persistent=False,
            )
        else:
            weights = torch.tensor([float(w) for w in scale_ord_class_weights], dtype=torch.float32)
            if weights.numel() != self.num_classes:
                raise ValueError(
                    "scale_ord_class_weights must have "
                    f"{self.num_classes} values, got {weights.numel()}"
                )
            self.register_buffer("scale_ord_class_weights", weights, persistent=False)

    def _assign_single(
        self,
        targets: torch.Tensor,
        input_length: int,
        level_lengths: list[int],
        device: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Per-sample assignment. Returns (cls_label, bbox_target, pos_mask)
        lists with one entry per level.

        ``cls_label[i]`` : ``(L_i,)`` long, ``num_classes`` for background.
        ``bbox_target[i]`` : ``(L_i, 2)``, (l, r) distances (only valid at pos).
        ``pos_mask[i]`` : ``(L_i,)`` bool.
        ``cls_valid_mask[i]`` : ``(L_i,)`` bool. False marks ignored positives
        such as P2 ``unclear`` events: they are still localization positives
        but do not contribute to classification loss.
        """
        cls_labels: list[torch.Tensor] = []
        bbox_targets: list[torch.Tensor] = []
        pos_masks: list[torch.Tensor] = []
        cls_valid_masks: list[torch.Tensor] = []
        gt_width_targets: list[torch.Tensor] = []

        # Unpack targets (K, 3): class_id, center_norm, width_norm.
        if targets.numel() == 0:
            for L, s in zip(level_lengths, self.strides):
                cls_labels.append(torch.full((L,), self.num_classes, dtype=torch.long, device=device))
                bbox_targets.append(torch.zeros((L, 2), device=device))
                pos_masks.append(torch.zeros((L,), dtype=torch.bool, device=device))
                cls_valid_masks.append(torch.ones((L,), dtype=torch.bool, device=device))
                gt_width_targets.append(torch.zeros((L,), device=device))
            return cls_labels, bbox_targets, pos_masks, cls_valid_masks, gt_width_targets

        gt_cls = targets[:, 0].long().to(device)
        gt_center = targets[:, 1].to(device) * input_length
        gt_width = targets[:, 2].to(device) * input_length
        if targets.shape[1] >= 4:
            gt_cls_weight = targets[:, 3].to(device).float()
        else:
            gt_cls_weight = torch.ones_like(gt_width, dtype=torch.float32, device=device)
        gt_left = gt_center - gt_width / 2
        gt_right = gt_center + gt_width / 2
        gt_area = gt_width  # 1D "area" = width

        for L, s, (lo, hi) in zip(level_lengths, self.strides, self.regress_ranges):
            coords = (torch.arange(L, device=device, dtype=torch.float32) + 0.5) * s  # (L,)
            # Distances to every gt: (L, K)
            l_dist = coords[:, None] - gt_left[None, :]
            r_dist = gt_right[None, :] - coords[:, None]
            inside = (l_dist > 0) & (r_dist > 0)
            max_dist = torch.maximum(l_dist, r_dist)
            in_range = (max_dist >= lo) & (max_dist <= hi)
            candidate = inside & in_range  # (L, K)

            # For each point, select GT with smallest area among candidates.
            areas_exp = gt_area[None, :].expand_as(candidate).clone().to(torch.float32)
            areas_exp[~candidate] = float("inf")
            min_area, best_gt = areas_exp.min(dim=1)  # (L,)
            pos = torch.isfinite(min_area)

            cls_label = torch.full((L,), self.num_classes, dtype=torch.long, device=device)
            bbox_target = torch.zeros((L, 2), device=device)
            cls_valid = torch.ones((L,), dtype=torch.bool, device=device)
            gt_width_target = torch.zeros((L,), device=device)
            if pos.any():
                sel_gt = best_gt[pos]
                cls_label[pos] = gt_cls[sel_gt]
                cls_valid[pos] = gt_cls_weight[sel_gt] > 0
                bbox_target[pos, 0] = l_dist[pos, sel_gt]
                bbox_target[pos, 1] = r_dist[pos, sel_gt]
                gt_width_target[pos] = gt_width[sel_gt]

            cls_labels.append(cls_label)
            bbox_targets.append(bbox_target)
            pos_masks.append(pos)
            cls_valid_masks.append(cls_valid)
            gt_width_targets.append(gt_width_target)

        return cls_labels, bbox_targets, pos_masks, cls_valid_masks, gt_width_targets

    def forward(
        self,
        head_out: dict[str, list[torch.Tensor]],
        targets: list[torch.Tensor],
        input_length: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cls_logits = head_out["cls_logits"]  # list of (B, nc, L_i)
        bbox_preds = head_out["bbox_preds"]  # list of (B, 2, L_i)
        ctr_preds = head_out["centernesses"]  # list of (B, 1, L_i)
        device = cls_logits[0].device
        B = cls_logits[0].shape[0]
        level_lengths = [t.shape[-1] for t in cls_logits]

        # Per-sample assignment.
        per_sample = [
            self._assign_single(targets[b], input_length, level_lengths, device)
            for b in range(B)
        ]

        # Flatten across batch and levels, aligning preds and targets.
        all_cls_logits = []
        all_cls_targets = []
        all_cls_valid = []
        pos_bbox_pred = []
        pos_bbox_target = []
        pos_ctr_pred = []
        pos_ctr_target = []
        pos_gt_width = []

        for i in range(len(level_lengths)):
            L_i = level_lengths[i]
            cls_lvl = cls_logits[i].permute(0, 2, 1).reshape(-1, self.num_classes)  # (B*L, nc)
            reg_lvl = bbox_preds[i].permute(0, 2, 1).reshape(-1, 2)  # (B*L, 2)
            ctr_lvl = ctr_preds[i].permute(0, 2, 1).reshape(-1)  # (B*L,)

            cls_tgt_lvl = torch.cat([per_sample[b][0][i] for b in range(B)], dim=0)  # (B*L,)
            bbox_tgt_lvl = torch.cat([per_sample[b][1][i] for b in range(B)], dim=0)  # (B*L, 2)
            pos_lvl = torch.cat([per_sample[b][2][i] for b in range(B)], dim=0)  # (B*L,)
            cls_valid_lvl = torch.cat([per_sample[b][3][i] for b in range(B)], dim=0)  # (B*L,)
            gt_width_lvl = torch.cat([per_sample[b][4][i] for b in range(B)], dim=0)  # (B*L,)

            # One-hot classification target (num_classes for background -> all zeros).
            cls_onehot = torch.zeros_like(cls_lvl)
            fg = (cls_tgt_lvl >= 0) & (cls_tgt_lvl < self.num_classes)
            if fg.any():
                cls_onehot[fg, cls_tgt_lvl[fg]] = 1.0
            all_cls_logits.append(cls_lvl)
            all_cls_targets.append(cls_onehot)
            all_cls_valid.append(cls_valid_lvl)

            if pos_lvl.any():
                pos_bbox_pred.append(reg_lvl[pos_lvl])
                pos_bbox_target.append(bbox_tgt_lvl[pos_lvl])
                pos_ctr_pred.append(ctr_lvl[pos_lvl])
                pos_ctr_target.append(_centerness_target(bbox_tgt_lvl[pos_lvl]))
                pos_gt_width.append(gt_width_lvl[pos_lvl])

        cls_logits_cat = torch.cat(all_cls_logits, dim=0)
        cls_targets_cat = torch.cat(all_cls_targets, dim=0)
        cls_valid_cat = torch.cat(all_cls_valid, dim=0)
        num_pos = sum(int(p.numel()) for p in pos_ctr_pred)
        num_pos_clamped = max(num_pos, 1)

        cls_loss_matrix = _sigmoid_focal_loss(
            cls_logits_cat, cls_targets_cat, self.alpha, self.gamma
        )
        positive_class_weights = 1.0 + cls_targets_cat * (self.class_weights[None, :] - 1.0)
        cls_loss_all = (cls_loss_matrix * positive_class_weights).sum(dim=1)
        cls_loss = (
            cls_loss_all[cls_valid_cat].sum()
            / num_pos_clamped
        )
        scale_ord_loss = cls_loss.new_zeros(())
        if self.lambda_scale_ord > 0 and self.num_classes > 1:
            known_pos = cls_valid_cat & (cls_targets_cat.sum(dim=1) > 0)
            if known_pos.any():
                pos_logits = cls_logits_cat[known_pos]
                pos_targets = cls_targets_cat[known_pos]
                true_idx = pos_targets.argmax(dim=1)
                true_logits = pos_logits.gather(1, true_idx[:, None])
                class_idx = torch.arange(self.num_classes, device=device, dtype=torch.long)[None, :]
                distances = (class_idx - true_idx[:, None]).abs().to(pos_logits.dtype)
                margins = self.scale_ord_margin * distances
                violations = margins - (true_logits - pos_logits)
                non_true = class_idx != true_idx[:, None]
                per_class_weights = self.scale_ord_class_weights[true_idx][:, None]
                violation_weights = per_class_weights.expand_as(violations)
                relu_violations = F.relu(violations[non_true])
                relu_weights = violation_weights[non_true]
                scale_ord_loss = (
                    (relu_violations * relu_weights).sum()
                    / relu_weights.sum().clamp(min=1e-6)
                )

        if pos_bbox_pred:
            pred_lr = torch.cat(pos_bbox_pred, dim=0)
            tgt_lr = torch.cat(pos_bbox_target, dim=0)
            ctr_pred_cat = torch.cat(pos_ctr_pred, dim=0)
            ctr_tgt_cat = torch.cat(pos_ctr_target, dim=0)
            gt_width_cat = torch.cat(pos_gt_width, dim=0)
            # Weight IoU loss by centerness target to emphasise central points.
            iou_per = _iou_loss_1d(pred_lr, tgt_lr)
            bbox_weights = ctr_tgt_cat
            if self.long_bbox_loss_weight != 1.0:
                long_mask = gt_width_cat >= float(input_length) * self.long_bbox_min_width
                bbox_weights = bbox_weights * torch.where(
                    long_mask,
                    torch.full_like(bbox_weights, self.long_bbox_loss_weight),
                    torch.ones_like(bbox_weights),
                )
            bbox_loss = (iou_per * bbox_weights).sum() / bbox_weights.sum().clamp(min=1e-6)
            ctr_loss = F.binary_cross_entropy_with_logits(
                ctr_pred_cat, ctr_tgt_cat, reduction="mean"
            )
        else:
            bbox_loss = cls_loss.new_zeros(())
            ctr_loss = cls_loss.new_zeros(())

        total = (
            self.lambda_cls * cls_loss
            + self.lambda_bbox * bbox_loss
            + self.lambda_ctr * ctr_loss
            + self.lambda_scale_ord * scale_ord_loss
        )
        parts = {
            "loss/total": float(total.detach()),
            "loss/cls": float(cls_loss.detach()),
            "loss/bbox": float(bbox_loss.detach()),
            "loss/ctr": float(ctr_loss.detach()),
            "loss/scale_ord": float(scale_ord_loss.detach()),
            "n_pos_points": float(num_pos),
            "long_bbox_loss_weight": float(self.long_bbox_loss_weight),
        }
        return total, parts
