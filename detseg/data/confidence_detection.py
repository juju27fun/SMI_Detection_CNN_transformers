"""Manifest-backed detection data with explicit supervision confidence."""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class ConfidenceTarget:
    """One trace's targets and its explicit objectness policy."""

    targets: torch.Tensor
    weights: torch.Tensor
    objectness_policy: str
    source_id: str
    ignored_intervals: tuple[tuple[int, int], ...] = ()

    def to(self, device: torch.device | str) -> "ConfidenceTarget":
        return ConfidenceTarget(
            targets=self.targets.to(device), weights=self.weights.to(device),
            objectness_policy=self.objectness_policy, source_id=self.source_id,
            ignored_intervals=self.ignored_intervals,
        )


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _normalize(signal: np.ndarray) -> np.ndarray:
    return (signal - float(signal.mean())) / (float(signal.std()) + 1e-8)


class ConfidenceDetectionDataset(Dataset):
    """Consume ``confidence-detection-manifest-v1`` without implicit negatives."""

    def __init__(
        self, manifest_root: str | Path, workspace_root: str | Path, *,
        outer_fold: int, role: str, normalize: bool = True,
        augment: bool = False, aug_seed: int = 42,
    ) -> None:
        if outer_fold not in range(5):
            raise ValueError("outer_fold must be in [0, 4]")
        if role not in {"train", "validation", "test", "corpus_inference"}:
            raise ValueError("role must be train, validation, test or corpus_inference")
        self.manifest_root = Path(manifest_root)
        self.workspace_root = Path(workspace_root)
        contract = json.loads((self.manifest_root / "dataset-contract.json").read_text())
        if contract.get("format") != "confidence-detection-manifest-v1":
            raise ValueError("unsupported confidence detection manifest")
        traces = _jsonl(self.manifest_root / "traces.jsonl")
        events = _jsonl(self.manifest_root / "events.jsonl")
        self.events_by_source: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            if event["identity_state"] != "ambiguous_event":
                self.events_by_source.setdefault(event["source_id"], []).append(event)
        validation_fold = (outer_fold + 1) % 5
        selected = []
        for trace in traces:
            fold = trace["audit_fold"]
            if trace["training_excluded"]:
                continue
            if role == "corpus_inference" and trace["inference_fold"] == outer_fold:
                selected.append(trace)
            elif role == "test" and fold == outer_fold:
                selected.append(trace)
            elif role == "validation" and fold == validation_fold:
                selected.append(trace)
            elif role == "train" and (
                trace["review_state"] == "mad_weak"
                or (fold is not None and fold not in {outer_fold, validation_fold})
            ):
                selected.append(trace)
        self.traces = sorted(selected, key=lambda row: row["source_id"])
        self.normalize = normalize
        self.augment = augment and role == "train"
        self.rng = np.random.default_rng(aug_seed)
        if not self.traces:
            raise ValueError(f"empty {role} dataset for fold {outer_fold}")

    def __len__(self) -> int:
        return len(self.traces)

    def _augment(self, signal: np.ndarray) -> np.ndarray:
        factor = float(self.rng.uniform(0.9, 1.1))
        sigma = float(signal.std()) * float(self.rng.uniform(0.03, 0.06))
        return signal * factor + self.rng.normal(0, sigma, signal.shape).astype(signal.dtype)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ConfidenceTarget]:
        trace = self.traces[index]
        signal = np.load(self.workspace_root / trace["signal_path"]).astype(np.float32)
        if signal.ndim != 1 or signal.shape[0] != int(trace["signal_length"]):
            raise ValueError(f"invalid signal shape for {trace['source_id']}: {signal.shape}")
        if self.augment:
            signal = self._augment(signal)
        if self.normalize:
            signal = _normalize(signal)
        length = signal.shape[0]
        targets, weights = [], []
        for event in self.events_by_source.get(trace["source_id"], []):
            width = max(int(event["support_end"]) - int(event["support_start"]), 1)
            targets.append([event["class_id"], event["center"] / length, width / length])
            event_weights = event["weights"]
            weights.append([
                event_weights["presence"], event_weights["class"],
                event_weights["center"], event_weights["box"],
            ])
        return torch.from_numpy(signal).unsqueeze(0), ConfidenceTarget(
            targets=torch.tensor(targets, dtype=torch.float32).reshape(-1, 3),
            weights=torch.tensor(weights, dtype=torch.float32).reshape(-1, 4),
            objectness_policy=trace["objectness_policy"], source_id=trace["source_id"],
        )

    def effective_class_weights(self, num_classes: int = 3) -> torch.Tensor:
        counts = torch.zeros(num_classes, dtype=torch.float64)
        for trace in self.traces:
            for event in self.events_by_source.get(trace["source_id"], []):
                counts[int(event["class_id"])] += float(event["weights"]["class"])
        if (counts <= 0).any():
            raise ValueError(f"cannot balance missing weighted classes: {counts.tolist()}")
        return (counts.sum() / (num_classes * counts)).to(dtype=torch.float32)


class SyntheticSubsetDataset(Dataset):
    """Read the leakage-scrubbed synthetic subset without copying signals."""

    def __init__(
        self, manifest_root: str | Path, workspace_root: str | Path, *,
        split: str, partition: str | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root)
        self.rows = [row for row in _jsonl(Path(manifest_root) / "synthetic_subset.jsonl") if row["split"] == split]
        if partition not in {None, "selection", "report"}:
            raise ValueError("partition must be selection, report or None")
        if partition is not None:
            parity = 0 if partition == "selection" else 1
            self.rows = [row for row in self.rows if int(row["group_id"]) % 2 == parity]
        if not self.rows:
            raise ValueError(f"empty synthetic split: {split}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ConfidenceTarget]:
        row = self.rows[index]
        signal = _normalize(np.load(self.workspace_root / row["signal_path"]).astype(np.float32))
        labels = [
            [float(value) for value in line.split()]
            for line in (self.workspace_root / row["label_path"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        targets = torch.tensor(labels, dtype=torch.float32).reshape(-1, 3)
        return torch.from_numpy(signal).unsqueeze(0), ConfidenceTarget(
            targets=targets, weights=torch.ones((targets.shape[0], 4)),
            objectness_policy="all_cells_negative", source_id=row["long_id"],
            ignored_intervals=tuple(
                (boundary - 300, boundary + 300)
                for boundary in (16384, 32768, 49152)
            ),
        )


class LedgerWave8ReplayDataset(Dataset):
    """Materialize one immutable ledger-Wave8like replay fold on demand."""

    FORMAT = "LedgerWave8ReplayManifestV1"

    def __init__(
        self, manifest_root: str | Path, workspace_root: str | Path, *,
        fold: int, normalize: bool = True,
    ) -> None:
        if fold not in range(5):
            raise ValueError("fold must be in [0, 4]")
        self.manifest_root = Path(manifest_root)
        self.workspace_root = Path(workspace_root)
        contract_path = self.manifest_root / "dataset-contract.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if contract.get("format") != self.FORMAT:
            raise ValueError("unsupported ledger Wave8like replay manifest")
        if int(contract.get("long_length", 0)) != 65_536:
            raise ValueError("ledger Wave8like replay must contain 65,536-sample signals")
        self.dataset_id = str(contract["dataset_id"])
        self.contract_sha256 = hashlib.sha256(contract_path.read_bytes()).hexdigest()
        self.rows = _jsonl(self.manifest_root / f"fold_{fold}.jsonl")
        if not self.rows or any(int(row.get("fold", -1)) != fold for row in self.rows):
            raise ValueError(f"invalid or empty replay fold {fold}")
        if any(row.get("schema") != self.FORMAT for row in self.rows):
            raise ValueError("replay row schema differs from dataset contract")
        self.normalize = normalize
        self._materialized: dict[str, np.ndarray] = {}
        self._signal_cache: dict[str, np.ndarray] = {}
        self._filtered_noise_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _signal(self, row: dict[str, Any]) -> np.ndarray:
        recipe_id = str(row["recipe_id"])
        if recipe_id not in self._materialized:
            try:
                from particles2snr.ledger_wave8like import materialize_recipe
            except ImportError as exc:  # pragma: no cover - environment contract
                raise RuntimeError(
                    "particles2snr-pipeline must be installed to materialize ledger replay"
                ) from exc
            signal = materialize_recipe(
                row,
                self.workspace_root,
                signal_cache=self._signal_cache,
                filtered_noise_cache=self._filtered_noise_cache,
            ).astype(np.float32)
            if self.normalize:
                signal = _normalize(signal).astype(np.float32, copy=False)
            signal.setflags(write=False)
            self._materialized[recipe_id] = signal
        return self._materialized[recipe_id]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ConfidenceTarget]:
        row = self.rows[index]
        signal = self._signal(row)
        length = int(row["signal_length"])
        if signal.shape != (length,):
            raise ValueError(f"invalid replay signal shape for {row['recipe_id']}: {signal.shape}")
        targets, weights = [], []
        for event in row["events"]:
            width = max(int(event["support_end"]) - int(event["support_start"]), 1)
            targets.append([event["class_id"], event["center"] / length, width / length])
            event_weights = event["weights"]
            weights.append([
                event_weights["presence"], event_weights["class"],
                event_weights["center"], event_weights["box"],
            ])
        policy = row["objectness_policy"]
        if policy == "all_cells_negative_except_masks":
            policy = "all_cells_negative"
        elif policy != "positive_cells_only":
            raise ValueError(f"unsupported replay objectness policy: {policy}")
        return torch.from_numpy(signal.copy()).unsqueeze(0), ConfidenceTarget(
            targets=torch.tensor(targets, dtype=torch.float32).reshape(-1, 3),
            weights=torch.tensor(weights, dtype=torch.float32).reshape(-1, 4),
            objectness_policy=policy,
            source_id=str(row["recipe_id"]),
            ignored_intervals=tuple(
                (int(start), int(end)) for start, end in row["masked_intervals"]
            ),
        )


class LedgerWave8ReservedNoiseDataset(Dataset):
    """The hash-held-out ``noise@v1`` traces used only for final evaluation."""

    def __init__(self, manifest_root: str | Path, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root)
        self.rows = _jsonl(Path(manifest_root) / "noise_reserved.jsonl")
        if len(self.rows) != 61:
            raise ValueError(f"expected 61 reserved noise traces, got {len(self.rows)}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.workspace_root / row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"reserved noise hash drift: {row['noise_id']}")
        signal = _normalize(np.load(path, allow_pickle=False).astype(np.float32).reshape(-1))
        return torch.from_numpy(signal).unsqueeze(0), {
            "source_id": row["noise_id"], "signal_sha256": row["sha256"],
            "kind": "reserved_noise_trace",
        }


class ConfidenceControlDataset(Dataset):
    """Unique control signals with all loci retained as metadata."""

    def __init__(
        self, manifest_root: str | Path, workspace_root: str | Path, *,
        excluded_fold: int | None = None, included_fold: int | None = None,
        kinds: tuple[str, ...] = ("verified_empty_trace", "verified_artifact_locus"),
    ) -> None:
        self.workspace_root = Path(workspace_root)
        controls = [
            row for row in _jsonl(Path(manifest_root) / "controls.jsonl")
            if row["kind"] in kinds
            and (excluded_fold is None or row["fold"] != excluded_fold)
            and (included_fold is None or row["fold"] == included_fold)
        ]
        grouped: dict[str, dict[str, Any]] = {}
        for control in controls:
            entry = grouped.setdefault(control["source_id"], {
                "source_id": control["source_id"], "signal_path": control["signal_path"],
                "signal_sha256": control["signal_sha256"], "controls": [],
            })
            entry["controls"].append(control)
        self.rows = sorted(grouped.values(), key=lambda row: row["source_id"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        signal = _normalize(np.load(self.workspace_root / row["signal_path"]).astype(np.float32))
        return torch.from_numpy(signal).unsqueeze(0), row


def control_collate(batch):
    return torch.stack([item[0] for item in batch]), [item[1] for item in batch]


def confidence_collate(batch: Iterable[tuple[torch.Tensor, ConfidenceTarget]]):
    items = list(batch)
    return torch.stack([item[0] for item in items]), [item[1] for item in items]
