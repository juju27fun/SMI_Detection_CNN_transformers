"""Segmentation loss: cross-entropy + soft Dice (+ T-MSE for MS-TCN++).

`SegLoss` accepts either a single logits tensor `(B, nc, L)` or a list of
such tensors (one per stage, MS-TCN++ training convention). The interface
mirrors `Yolo1DLoss`: `forward(...)` returns `(total_loss, parts_dict)`,
where `parts_dict` holds scalar floats for W&B logging.

Components:
- Cross-entropy on per-pixel class logits.
- Soft Dice computed per non-background class, averaged over classes.
- T-MSE (MS-TCN++ only): squared log-softmax differences between adjacent
  timesteps, with absolute difference clipped to `tmse_threshold`.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


LogitsLike = Union[torch.Tensor, Sequence[torch.Tensor]]


def _soft_dice_loss(
    logits: torch.Tensor,
    mask: torch.Tensor,
    num_classes: int,
    ignore_index: int = -100,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Soft Dice loss averaged over non-background classes (c >= 1)."""
    probs = F.softmax(logits, dim=1)            # (B, nc, L)
    valid = (mask != ignore_index)              # (B, L) bool
    valid_f = valid.float().unsqueeze(1)        # (B, 1, L)

    # One-hot target with ignored pixels zeroed out.
    safe_mask = mask.clamp(min=0)
    one_hot = F.one_hot(safe_mask, num_classes=num_classes).permute(0, 2, 1).float()
    one_hot = one_hot * valid_f                 # (B, nc, L)
    probs = probs * valid_f

    dice_per_class: List[torch.Tensor] = []
    for c in range(1, num_classes):             # skip background
        p_c = probs[:, c]                       # (B, L)
        g_c = one_hot[:, c]                     # (B, L)
        inter = (p_c * g_c).sum()
        denom = p_c.sum() + g_c.sum()
        dice_c = (2.0 * inter + eps) / (denom + eps)
        dice_per_class.append(1.0 - dice_c)

    if not dice_per_class:
        return logits.new_zeros(())
    return torch.stack(dice_per_class).mean()


def _tmse_loss(logits: torch.Tensor, threshold: float) -> torch.Tensor:
    """Truncated MSE on log-softmax differences between adjacent timesteps."""
    if logits.shape[-1] < 2:
        return logits.new_zeros(())
    log_probs = F.log_softmax(logits, dim=1)
    delta = log_probs[:, :, 1:] - log_probs[:, :, :-1]
    # Clip absolute difference to `threshold`, then square.
    clamped = torch.clamp(delta.abs(), max=threshold)
    return (clamped ** 2).mean()


class SegLoss(nn.Module):
    """Cross-entropy + soft Dice loss for dense segmentation.

    Parameters
    ----------
    num_classes : int
        Total number of classes including background.
    dice_weight : float, default 0.5
        Weight of the Dice term relative to cross-entropy.
    ignore_index : int, default -100
        Target value to ignore in the loss (passes through to both CE and Dice).
    tmse_weight : float, default 0.15
        Weight of the T-MSE term (only applied to multi-stage list inputs).
    tmse_threshold : float, default 4.0
        Clip value for the absolute log-prob difference in T-MSE.
    """

    def __init__(
        self,
        num_classes: int,
        dice_weight: float = 0.5,
        ignore_index: int = -100,
        tmse_weight: float = 0.15,
        tmse_threshold: float = 4.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.tmse_weight = tmse_weight
        self.tmse_threshold = tmse_threshold
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def _single_stage(
        self, logits: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (ce_loss, dice_loss) for one stage/tensor."""
        ce_loss = self.ce(logits, mask)
        dice_loss = _soft_dice_loss(
            logits, mask, self.num_classes, ignore_index=self.ignore_index,
        )
        return ce_loss, dice_loss

    def forward(
        self,
        logits: LogitsLike,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if isinstance(logits, torch.Tensor):
            # Single-stage path (all non-MS-TCN models + MS-TCN in eval mode).
            ce_loss, dice_loss = self._single_stage(logits, mask)
            tmse_loss = logits.new_zeros(())
            total = ce_loss + self.dice_weight * dice_loss
        else:
            # Multi-stage MS-TCN++ path: sum over stages.
            ce_accum = logits[0].new_zeros(())
            dice_accum = logits[0].new_zeros(())
            tmse_accum = logits[0].new_zeros(())
            for stage_logits in logits:
                stage_ce, stage_dice = self._single_stage(stage_logits, mask)
                ce_accum = ce_accum + stage_ce
                dice_accum = dice_accum + stage_dice
                tmse_accum = tmse_accum + _tmse_loss(stage_logits, self.tmse_threshold)
            ce_loss = ce_accum
            dice_loss = dice_accum
            tmse_loss = tmse_accum
            total = (
                ce_loss
                + self.dice_weight * dice_loss
                + self.tmse_weight * tmse_loss
            )

        parts = {
            "loss/total": float(total.detach().item()),
            "loss/ce": float(ce_loss.detach().item()),
            "loss/dice": float(dice_loss.detach().item()),
            "loss/tmse": float(tmse_loss.detach().item()),
        }
        return total, parts
