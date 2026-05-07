"""Common contract for 1D detection backbones.

Every detection backbone emits a **feature pyramid**: a list of feature maps
at increasing strides (by default 8, 16, 32), all projected to the same
channel count so downstream heads (FCOS, RetinaNet, DETR, ...) can be written
once and plugged on top of any backbone — CNN, transformer, or hybrid.

The base class handles:
  - the uniform channel projection (Conv1x1 + GroupNorm) after raw features,
    neutralising BatchNorm (CNN) vs LayerNorm (transformer) differences;
  - backwards-compatible ``.stride`` and ``.out_channels`` scalar properties
    (aliases for the last pyramid level) so the legacy ``YoloHead1D`` path
    keeps working while ``FCOS1DHead`` consumes the full list.

Subclasses implement ``forward_features`` returning the raw pyramid *before*
projection. The final ``forward`` pipes that through the projections.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class Backbone1D(nn.Module, ABC):
    """Abstract base class for 1D detection backbones.

    Parameters
    ----------
    feature_channels : tuple[int, ...]
        Raw channel count produced by ``forward_features`` at each pyramid
        level (before the uniform projection).
    strides : tuple[int, ...]
        Cumulative stride from the input signal to each pyramid level.
        Length must match ``feature_channels``. The last entry is the
        coarsest scale (largest stride).
    proj_channels : int, default 256
        Channel count after projection — uniform across all levels and all
        backbones. Detection heads see exactly ``proj_channels`` at every
        level regardless of backbone internal width.
    proj_groups : int, default 8
        Groups for ``GroupNorm`` in the projection. ``proj_channels`` must
        be a multiple of this.
    """

    def __init__(
        self,
        feature_channels: tuple[int, ...],
        strides: tuple[int, ...],
        proj_channels: int = 256,
        proj_groups: int = 8,
    ) -> None:
        super().__init__()
        if len(feature_channels) != len(strides):
            raise ValueError(
                f"feature_channels ({len(feature_channels)}) and strides "
                f"({len(strides)}) must have the same length"
            )
        if proj_channels % proj_groups != 0:
            raise ValueError(
                f"proj_channels={proj_channels} must be a multiple of "
                f"proj_groups={proj_groups}"
            )
        self._strides: tuple[int, ...] = tuple(int(s) for s in strides)
        self._out_channels_per_level: tuple[int, ...] = tuple(
            proj_channels for _ in strides
        )
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(c, proj_channels, kernel_size=1, bias=False),
                    nn.GroupNorm(proj_groups, proj_channels),
                )
                for c in feature_channels
            ]
        )

    @property
    def strides(self) -> tuple[int, ...]:
        return self._strides

    @property
    def out_channels_per_level(self) -> tuple[int, ...]:
        return self._out_channels_per_level

    @property
    def stride(self) -> int:
        """Legacy alias: stride of the deepest (last) pyramid level."""
        return self._strides[-1]

    @property
    def out_channels(self) -> int:
        """Legacy alias: channel count of the deepest pyramid level."""
        return self._out_channels_per_level[-1]

    @property
    def num_levels(self) -> int:
        return len(self._strides)

    @abstractmethod
    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Raw per-level feature maps, BEFORE the uniform channel projection.

        Must return a list of tensors of length ``num_levels``. Tensor ``i``
        has shape ``(B, feature_channels[i], L / strides[i])``.
        """
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = self.forward_features(x)
        if len(feats) != len(self.projections):
            raise RuntimeError(
                f"{type(self).__name__}.forward_features returned {len(feats)} "
                f"maps but backbone declares {len(self.projections)} levels"
            )
        return [proj(f) for proj, f in zip(self.projections, feats)]
