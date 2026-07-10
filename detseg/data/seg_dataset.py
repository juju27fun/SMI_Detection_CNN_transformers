"""Per-sample segmentation dataset for OFI particle signals.

Wraps `YoloSignalDataset` and converts interval labels to a per-sample mask
of size `(L,)` with values in `{0, 1, 2, 3}`:
    0 = background
    1 = particle class 0  (2um)
    2 = particle class 1  (4um)
    3 = particle class 2  (10um)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from detseg.data.yolo_dataset import YoloSignalDataset


def intervals_to_mask(targets: np.ndarray, length: int) -> np.ndarray:
    """Build a (length,) int64 mask from a (K, 3) targets array.

    Each row of `targets` is `[class_id, center_norm, width_norm]`. Mask uses
    `class_id + 1` so that 0 stays reserved for background.
    """
    mask = np.zeros(length, dtype=np.int64)
    for cid, cn, wn in targets:
        left = int(round((cn - wn / 2.0) * length))
        right = int(round((cn + wn / 2.0) * length))
        left = max(0, left)
        right = min(length, right)
        if right > left:
            mask[left:right] = int(cid) + 1
    return mask


class SegmentationDataset(Dataset):
    """Returns (signal, mask) pairs for dense segmentation.

    Parameters
    ----------
    root : str | Path
        Path to a YOLO dataset split directory, for example
        `data/yolo/canonical/yolo_dataset_v3/<split>/`.
    normalize, augment, aug_seed
        Forwarded to the underlying `YoloSignalDataset`.
    """

    def __init__(
        self,
        root: str | Path,
        normalize: bool = True,
        augment: bool = False,
        aug_seed: int | None = None,
    ):
        self._inner = YoloSignalDataset(
            root, normalize=normalize, augment=augment, aug_seed=aug_seed
        )

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, idx: int):
        signal_t, targets_t = self._inner[idx]  # (1, L), (K, 3)
        length = signal_t.shape[-1]
        mask_np = intervals_to_mask(targets_t.numpy(), length)
        mask_t = torch.from_numpy(mask_np)  # (L,) int64
        return signal_t, mask_t
