"""Lightweight 1D Feature Pyramid Network.

Thin top-down pathway (Lin et al. 2017, adapted to 1D): for each pyramid
level a ``Conv1x1`` lateral projects to a common channel count, the coarsest
level is upsampled and summed with the next lateral, and a final ``Conv3x1``
smooths each merged level. Backbones already emit uniform channels via the
``Backbone1D`` projection, so the lateral is identity-cheap here — FPN mostly
provides the **top-down context flow** that lets fine-resolution levels see
information from coarser scales.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FPN1D(nn.Module):
    """Top-down FPN for 1D feature pyramids.

    Parameters
    ----------
    in_channels_per_level : tuple[int, ...]
        Input channel count at each pyramid level (typically uniform, 256).
    out_channels : int, default 256
        Output channel count per level (uniform).
    num_groups : int, default 8
        Groups for ``GroupNorm`` in the smoothing convs.
    """

    def __init__(
        self,
        in_channels_per_level: tuple[int, ...],
        out_channels: int = 256,
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        self.num_levels = len(in_channels_per_level)
        self.laterals = nn.ModuleList(
            [nn.Conv1d(c, out_channels, kernel_size=1) for c in in_channels_per_level]
        )
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(num_groups, out_channels),
                )
                for _ in in_channels_per_level
            ]
        )
        self.out_channels = out_channels

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(feats) != self.num_levels:
            raise RuntimeError(
                f"FPN1D expected {self.num_levels} levels, got {len(feats)}"
            )
        # Laterals: level 0 is finest (smallest stride), level -1 is coarsest.
        laterals = [lat(f) for lat, f in zip(self.laterals, feats)]
        # Top-down: start from coarsest, upsample and add to next finer.
        for i in range(self.num_levels - 1, 0, -1):
            upsampled = F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-1], mode="nearest"
            )
            laterals[i - 1] = laterals[i - 1] + upsampled
        return [smooth(l) for smooth, l in zip(self.smooth, laterals)]
