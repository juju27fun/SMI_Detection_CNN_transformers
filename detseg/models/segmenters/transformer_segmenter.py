"""Transformer-backbone segmenters for dense 1D segmentation.

These adapters reuse the PatchTST and Swin-1D detection backbones and add a
lightweight top-down decoder that upsamples the feature pyramid back to the
input signal length. The public contract matches the other segmenters:
``forward(x) -> logits`` with shape ``(B, num_classes, L)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from detseg.models.backbones import PatchTST1DBackbone, Swin1DBackbone


class _PyramidSegmentationHead(nn.Module):
    """Top-down FPN-style decoder over same-width 1D backbone features."""

    def __init__(
        self,
        in_channels_per_level: tuple[int, ...],
        num_classes: int,
        decoder_channels: int = 128,
    ) -> None:
        super().__init__()
        self.laterals = nn.ModuleList(
            [
                nn.Conv1d(in_ch, decoder_channels, kernel_size=1)
                for in_ch in in_channels_per_level
            ]
        )
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        decoder_channels,
                        decoder_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(8, decoder_channels),
                    nn.GELU(),
                )
                for _ in in_channels_per_level
            ]
        )
        self.classifier = nn.Sequential(
            nn.Conv1d(
                decoder_channels,
                decoder_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, decoder_channels),
            nn.GELU(),
            nn.Conv1d(decoder_channels, num_classes, kernel_size=1),
        )

    def forward(self, features: list[torch.Tensor], output_length: int) -> torch.Tensor:
        if len(features) != len(self.laterals):
            raise RuntimeError(
                f"expected {len(self.laterals)} feature levels, got {len(features)}"
            )

        decoded = self.laterals[-1](features[-1])
        decoded = self.smooth[-1](decoded)
        for i in range(len(features) - 2, -1, -1):
            decoded = F.interpolate(
                decoded,
                size=features[i].shape[-1],
                mode="linear",
                align_corners=False,
            )
            decoded = decoded + self.laterals[i](features[i])
            decoded = self.smooth[i](decoded)

        logits = self.classifier(decoded)
        return F.interpolate(
            logits,
            size=output_length,
            mode="linear",
            align_corners=False,
        )


class _BackbonePyramidSegmenter(nn.Module):
    """Dense segmenter wrapper for a Backbone1D feature pyramid."""

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int = 4,
        decoder_channels: int = 128,
    ) -> None:
        super().__init__()
        if not hasattr(backbone, "out_channels_per_level"):
            raise AttributeError("backbone must expose .out_channels_per_level")
        self.backbone = backbone
        self.num_classes = num_classes
        self.head = _PyramidSegmentationHead(
            tuple(backbone.out_channels_per_level),
            num_classes=num_classes,
            decoder_channels=decoder_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x), output_length=x.shape[-1])


class PatchTSTSegmenter1D(_BackbonePyramidSegmenter):
    """PatchTST backbone plus a dense FPN-style segmentation decoder."""

    def __init__(
        self,
        num_classes: int = 4,
        decoder_channels: int = 128,
        **backbone_kwargs,
    ) -> None:
        super().__init__(
            PatchTST1DBackbone(**backbone_kwargs),
            num_classes=num_classes,
            decoder_channels=decoder_channels,
        )


class SwinSegmenter1D(_BackbonePyramidSegmenter):
    """Swin-1D backbone plus a dense FPN-style segmentation decoder."""

    def __init__(
        self,
        num_classes: int = 4,
        decoder_channels: int = 128,
        **backbone_kwargs,
    ) -> None:
        super().__init__(
            Swin1DBackbone(**backbone_kwargs),
            num_classes=num_classes,
            decoder_channels=decoder_channels,
        )
