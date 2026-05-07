"""Convert a 1D segmentation mask into the interval format used by mAP.

The segmentation masks use label 0 for background and labels 1..K for
particle classes. The detection mAP pipeline expects intervals with
class ids zero-indexed over the K particle classes. We scan the mask
for contiguous runs of the same non-background label, emit one interval
per run, and drop runs shorter than `min_length`.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def mask_to_intervals(
    mask: np.ndarray,
    min_length: int = 50,
) -> List[Tuple[int, float, float]]:
    """Return `[(class_id_zero_indexed, left, right), ...]` from a (L,) mask.

    Parameters
    ----------
    mask : np.ndarray
        1D int array with values in `{0, 1, 2, 3}`.
    min_length : int, default 50
        Drop runs strictly shorter than this many samples.
    """
    mask = np.asarray(mask)
    if mask.ndim != 1:
        raise ValueError(f"expected 1D mask, got {mask.ndim}D")

    intervals: List[Tuple[int, float, float]] = []
    L = int(mask.shape[0])
    if L == 0:
        return intervals

    # Find run boundaries via the change points.
    changes = np.nonzero(mask[1:] != mask[:-1])[0] + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [L]))

    for s, e in zip(starts, ends):
        label = int(mask[s])
        if label == 0:
            continue
        length = int(e - s)
        if length < min_length:
            continue
        intervals.append((label - 1, float(s), float(e)))
    return intervals
