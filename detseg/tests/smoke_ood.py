"""Build-verification smoke test for the OOD score extractors.

Validates the score-extraction side of the OOD pipeline (the part that
requires PyTorch + a real model) by pushing synthetic random batches
through a detector and every segmenter and asserting that the returned
score arrays have the expected shapes / dtypes / finiteness.

No real datasets, no checkpoints, no W&B. Runs on CPU in <30 s.
Invoke via `python -m detseg.tests.smoke_ood`.
"""

from __future__ import annotations

import numpy as np
import torch

from detseg.metrics import (
    compute_ood_scores_detection,
    compute_ood_scores_segmentation,
)
from detseg.models import build_detector, build_segmenter

SEGMENTATION_MODELS = ["phasenet", "ecg_delnet", "ed_tcn", "ms_tcn", "patchtst", "swin1d"]
LENGTH = 16384
TRANSFORMER_LENGTH = 1024


def _length_for_segmenter(name: str) -> int:
    if name in {"patchtst", "swin1d"}:
        return TRANSFORMER_LENGTH
    return LENGTH


class _ListLoader:
    """Tiny in-memory loader yielding pre-collated batches.

    Mimics a real DataLoader (iterable of batches) without the
    DataLoader machinery.
    """

    def __init__(self, batches):
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


def _smoke_detection() -> None:
    """Detection-side smoke: one backbone (fcn1d) over 4 random signals."""
    print("\n[detection / fcn1d]")
    torch.manual_seed(0)
    model = build_detector("fcn1d", num_classes=3)
    model.train(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params={n_params:,}  stride={model.stride}")

    # 4 random signals split into 2 batches of 2 to exercise multi-batch reduction.
    sigs = torch.randn(4, 1, LENGTH)
    fake_targets = [torch.zeros((0, 3), dtype=torch.float32) for _ in range(2)]
    batches = [
        (sigs[:2], fake_targets),
        (sigs[2:], fake_targets),
    ]
    loader = _ListLoader(batches)

    out = compute_ood_scores_detection(model, loader, torch.device("cpu"))
    for key in ("msp", "energy", "max_class_logit"):
        assert key in out, f"missing key {key}"
        arr = out[key]
        assert isinstance(arr, np.ndarray), f"{key} not ndarray"
        assert arr.shape == (4,), f"{key} shape {arr.shape} != (4,)"
        assert arr.dtype == np.float32, f"{key} dtype {arr.dtype}"
        assert np.isfinite(arr).all(), f"{key} non-finite: {arr}"
    print(f"  msp={out['msp']}")
    print(f"  energy={out['energy']}")


def _smoke_segmentation_one(name: str) -> int:
    """Segmentation-side smoke: one segmenter over 2 random signals.

    Returns the number of "core" OOD arrays produced (2: msp + energy).
    """
    print(f"\n[segmentation / {name}]")
    torch.manual_seed(0)
    model = build_segmenter(name, num_classes=4)
    model.train(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params={n_params:,}")

    length = _length_for_segmenter(name)
    sigs = torch.randn(2, 1, length)
    masks = torch.zeros(2, length, dtype=torch.long)
    batches = [(sigs, masks)]
    loader = _ListLoader(batches)

    out = compute_ood_scores_segmentation(model, loader, torch.device("cpu"))
    for key in ("msp", "energy", "mean_entropy"):
        assert key in out, f"missing key {key}"
        arr = out[key]
        assert isinstance(arr, np.ndarray), f"{key} not ndarray"
        assert arr.shape == (2,), f"{key} shape {arr.shape} != (2,)"
        assert arr.dtype == np.float32, f"{key} dtype {arr.dtype}"
        assert np.isfinite(arr).all(), f"{key} non-finite: {arr}"
    print(f"  msp={out['msp']}  energy={out['energy']}")
    return 2


def main() -> None:
    _smoke_detection()
    core_arrays = 0
    for name in SEGMENTATION_MODELS:
        core_arrays += _smoke_segmentation_one(name)
    print(f"\nOK: smoke OOD passed ({core_arrays} score arrays produced)")


if __name__ == "__main__":
    main()
