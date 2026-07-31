"""1D YOLO-style dataset loader for OFI particle signals.

Loads signals from `<root>/<split>/signals/*.npy` and the matching label files
from `<root>/<split>/labels/*.txt`. Each label line is `class_id center width`
in normalized coordinates (range [0, 1]). Empty label files = background
(noise) signals.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


_DATASET_METADATA_WARNED: set[Path] = set()
_Z8_WAVE8LIKE_FORMAT = "yolo-1d-long-sequence-z8-wave8like-development"


def _load_label_file(path: str) -> np.ndarray:
    """Return a (K, 3) float32 array of `[class_id, center, width]` rows.

    Empty file -> shape (0, 3).
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"Bad label line in {path}: {line!r}")
            cid = int(parts[0])
            cn = float(parts[1])
            wn = float(parts[2])
            rows.append([cid, cn, wn])
    if not rows:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def _dataset_root_from_split(root: Path) -> Path:
    if (root / "dataset.yaml").is_file():
        return root
    if (
        root.name in {"train", "val", "test"}
        and (root.parent / "dataset.yaml").is_file()
    ):
        return root.parent
    return root


def _extract_count(value) -> int | None:
    if isinstance(value, int):
        return value
    if not isinstance(value, dict):
        return None

    for key in ("total", "count", "n", "num_samples", "samples", "files"):
        count = value.get(key)
        if isinstance(count, int):
            return count

    for key in ("counts", "class_counts", "actual_counts"):
        counts = value.get(key)
        if isinstance(counts, dict):
            numeric = [v for v in counts.values() if isinstance(v, int)]
            if numeric and len(numeric) == len(counts):
                return int(sum(numeric))

    numeric = [v for v in value.values() if isinstance(v, int)]
    if numeric and len(numeric) == len(value):
        return int(sum(numeric))
    return None


def _warn_if_metadata_legacy_or_stale(split_root: Path, n_signal_files: int) -> None:
    dataset_root = _dataset_root_from_split(split_root)
    yaml_path = dataset_root / "dataset.yaml"
    if not yaml_path.is_file():
        return

    try:
        cache_key = dataset_root.resolve()
    except OSError:
        cache_key = dataset_root
    if cache_key in _DATASET_METADATA_WARNED:
        return
    _DATASET_METADATA_WARNED.add(cache_key)

    try:
        import yaml
    except ImportError:
        warnings.warn(
            f"{dataset_root}: dataset.yaml exists but PyYAML is unavailable; "
            "legacy metadata checks were skipped.",
            stacklevel=3,
        )
        return

    try:
        with yaml_path.open("r") as f:
            meta = yaml.safe_load(f) or {}
    except Exception as exc:
        warnings.warn(
            f"{dataset_root}: could not parse dataset.yaml for legacy metadata "
            f"checks ({exc}).",
            stacklevel=3,
        )
        return

    if not isinstance(meta, dict):
        return
    if meta.get("format") == _Z8_WAVE8LIKE_FORMAT:
        return

    issues: list[str] = []
    if "generation_params" not in meta:
        issues.append("missing generation_params")
    if "audit_results" not in meta:
        issues.append("missing audit_results")

    split = split_root.name if split_root.name in {"train", "val", "test"} else None
    splits = meta.get("splits")
    if split and isinstance(splits, dict):
        expected = _extract_count(splits.get(split))
        if expected is not None and expected != n_signal_files:
            issues.append(
                f"dataset.yaml split count for {split} is {expected}, "
                f"actual signals/*.npy count is {n_signal_files}"
            )

    if issues:
        warnings.warn(
            f"{dataset_root}: legacy/stale dataset metadata detected: "
            + "; ".join(issues)
            + ". This is non-fatal, but prefer an audited canonical dataset "
              "for new workflows or regenerate/audit this dataset.",
            stacklevel=3,
        )


class YoloSignalDataset(Dataset):
    """Loads (signal, targets) pairs for 1D detection.

    Parameters
    ----------
    root : str | Path
        Path to a YOLO dataset split directory, for example
        `datasets/processed/yolo-v3/v1/<split>/` (must contain
        `signals/` and `labels/`).
    normalize : bool, default True
        Per-signal z-score normalization.
    augment : bool, default False
        Apply mild amplitude/noise augmentation. Should only be enabled for
        the training split.
    aug_seed : int | None
        Optional seed for the augmentation RNG. If None, uses random state.
    transform : Callable[[Tensor], Tensor] | None, default None
        Optional callable applied to the ``(1, L)`` signal tensor after
        normalization, before return. Used by the decimation sweep
        (``AdaptiveBandpassDecimate``); labels are stored in YOLO normalized
        coordinates so they remain valid after any length-preserving or
        length-reducing transform.

    Notes
    -----
    When ``augment=True`` and the root directory contains files already
    augmented offline by ``generate_yolo_dataset.py`` (suffix ``_aug_``),
    the runtime augmentation is skipped for those files — otherwise
    augmentation would compound silently. A one-time warning is emitted.

    ``aug_seed`` alone does not guarantee bit-identical batches across
    runs when the DataLoader uses ``num_workers > 0``: each worker forks
    the parent numpy state and consumes it non-deterministically. Pair
    with a ``worker_init_fn`` that reseeds per worker id — see
    ``detseg/train_detection.py::_seed_worker``.
    """

    def __init__(
        self,
        root: str | Path,
        normalize: bool = True,
        augment: bool = False,
        aug_seed: int | None = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self.root = Path(root)
        self.signals_dir = self.root / "signals"
        self.labels_dir = self.root / "labels"
        if not self.signals_dir.is_dir():
            raise FileNotFoundError(f"Missing signals dir: {self.signals_dir}")
        if not self.labels_dir.is_dir():
            raise FileNotFoundError(f"Missing labels dir: {self.labels_dir}")

        self.signal_files = sorted(self.signals_dir.glob("*.npy"))
        if not self.signal_files:
            raise RuntimeError(f"No .npy files found in {self.signals_dir}")
        _warn_if_metadata_legacy_or_stale(self.root, len(self.signal_files))

        self.normalize = normalize
        self.augment = augment
        self.transform = transform
        self.rng = np.random.default_rng(aug_seed)

        # Detect whether the dataset already contains offline-augmented copies.
        # We memoise per-file so __getitem__ stays O(1), and warn once so that
        # users who intend to stack offline + online aug can see it explicitly.
        self._is_offline_aug = {
            p.stem: ("_aug_" in p.stem) for p in self.signal_files
        }
        if self.augment and any(self._is_offline_aug.values()):
            warnings.warn(
                f"{self.root}: contains offline-augmented signals (suffix "
                "'_aug_') AND runtime augmentation is enabled. Runtime "
                "augmentation will be SKIPPED for those files to prevent "
                "silent compounding. Pass augment=False if you only want "
                "the offline copies, or re-generate the dataset without "
                "--balance to disable offline aug.",
                stacklevel=2,
            )

    def __len__(self) -> int:
        return len(self.signal_files)

    def _augment(self, signal: np.ndarray) -> np.ndarray:
        # Same families as generate_yolo_dataset.py / DETECTION_DESIGN.md.
        choice = self.rng.integers(0, 3)
        if choice == 0:  # amplitude
            return signal * float(self.rng.uniform(0.85, 1.15))
        if choice == 1:  # additive gaussian noise
            sigma = float(np.std(signal)) * float(self.rng.uniform(0.03, 0.08))
            return signal + self.rng.normal(0, sigma, signal.shape).astype(signal.dtype)
        # combined
        factor = float(self.rng.uniform(0.9, 1.1))
        sigma = float(np.std(signal)) * float(self.rng.uniform(0.03, 0.06))
        return signal * factor + self.rng.normal(0, sigma, signal.shape).astype(signal.dtype)

    def __getitem__(self, idx: int):
        sig_path = self.signal_files[idx]
        signal = np.load(sig_path).astype(np.float32)
        if signal.ndim != 1:
            raise ValueError(f"Expected 1D signal, got shape {signal.shape} for {sig_path}")

        if self.augment and not self._is_offline_aug.get(sig_path.stem, False):
            signal = self._augment(signal)

        if self.normalize:
            mu = float(signal.mean())
            sd = float(signal.std()) + 1e-8
            signal = (signal - mu) / sd

        # Add channel dim: (1, L)
        signal_t = torch.from_numpy(signal).unsqueeze(0)

        if self.transform is not None:
            signal_t = self.transform(signal_t)

        lbl_path = self.labels_dir / (sig_path.stem + ".txt")
        targets = _load_label_file(str(lbl_path))
        targets_t = torch.from_numpy(targets)  # (K, 3) float32

        return signal_t, targets_t


def yolo_collate(batch):
    """Collate variable-length targets into a list, signals into a tensor.

    Returns
    -------
    signals : Tensor (B, 1, L)
    targets : list[Tensor]   length B, each (K_i, 3)
    """
    signals = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return signals, targets
