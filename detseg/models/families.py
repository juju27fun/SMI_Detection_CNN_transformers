"""Architectural family mapping for the detection zoo.

Plot and aggregation code groups backbones by **family** so the
CNN-vs-Transformer story in ``directive.md`` is visible at a glance.
Three families are recognised:

- ``CNN``          : plain convolutional nets (flat or hierarchical).
- ``CNN-modern``   : convolutional nets that borrow transformer design
  choices (depthwise + LN + GELU + inverted-MLP). ``ConvNeXt-1D`` sits
  here; it is not a transformer but it is not a classical CNN either.
- ``Transformer``  : attention-based models (windowed or global).

The same 8+1 palette used throughout ``detseg/plotting.py`` is reused
here so every figure can switch between a per-backbone view and a
per-family view without redefining colours.
"""

from __future__ import annotations

from typing import Literal

Family = Literal["CNN", "CNN-modern", "Transformer"]


BACKBONE_FAMILY: dict[str, Family] = {
    "fcn1d":       "CNN",
    "resnet1d":    "CNN",
    "inception1d": "CNN",
    "tcn1d":       "CNN",
    "conv1d_gap":  "CNN",
    "convnext1d":  "CNN-modern",
    "swin1d":      "Transformer",
    "patchtst":    "Transformer",
    "patchtst_compact": "Transformer",
    "patchtst_pretrained": "Transformer",
    "patchtst_pretrained_frozen": "Transformer",
    "patchtst_pretrained_full": "Transformer",
    "moment_official": "Transformer",
    "moment_official_frozen": "Transformer",
    "moment_official_full": "Transformer",
}


FAMILY_ORDER: tuple[Family, ...] = ("CNN", "CNN-modern", "Transformer")


# Okabe-Ito-compatible family colors. Picked so that the three hues are
# unambiguous in greyscale: blue (CNN) is the lightest, green
# (CNN-modern) mid-value, reddish purple (Transformer) darkest.
FAMILY_COLORS: dict[Family, str] = {
    "CNN":         "#0072B2",   # blue (OI)
    "CNN-modern":  "#009E73",   # bluish green (OI)
    "Transformer": "#CC79A7",   # reddish purple (OI)
}


# Hatches let a print reader distinguish families even under grayscale
# conversion or on monochrome slides.
FAMILY_HATCHES: dict[Family, str] = {
    "CNN":         "",
    "CNN-modern":  "xxx",
    "Transformer": "///",
}


# Marker shape = family primary identifier when per-backbone markers are
# too many. Used by summary-level plots (seed_variance_headline) where
# only family cohorts matter.
FAMILY_MARKERS: dict[Family, str] = {
    "CNN":         "o",
    "CNN-modern":  "s",
    "Transformer": "D",
}


def family_of(backbone: str) -> Family:
    """Return the family of a backbone; defaults to ``'CNN'`` if unknown
    so a new baseline never silently breaks plotting code.
    """
    return BACKBONE_FAMILY.get(backbone, "CNN")


def backbones_by_family() -> dict[Family, list[str]]:
    """Inverse of BACKBONE_FAMILY, keyed by family in canonical order."""
    out: dict[Family, list[str]] = {f: [] for f in FAMILY_ORDER}
    for bb, fam in BACKBONE_FAMILY.items():
        out[fam].append(bb)
    for fam in out:
        out[fam].sort()
    return out


__all__ = [
    "Family",
    "BACKBONE_FAMILY",
    "FAMILY_ORDER",
    "FAMILY_COLORS",
    "FAMILY_HATCHES",
    "FAMILY_MARKERS",
    "family_of",
    "backbones_by_family",
]
