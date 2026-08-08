from __future__ import annotations

import csv
import hashlib
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from detseg.audit_z8_wave8like import FORMAT
from detseg.data.z8_wave8like import (
    JoinGuardGeometry,
    guard_aware_development_metrics,
    manifest_parity_validation_split,
)
from detseg.losses import Yolo1DLoss
from detseg.preflight_data_gate import run_pretraining_gate


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_objectness_mask_excludes_only_negative_cells() -> None:
    logits = torch.zeros(1, 6, 4, requires_grad=True)
    targets = [torch.empty((0, 3), dtype=torch.float32)]
    valid = torch.tensor([True, False, True, True])
    loss, parts = Yolo1DLoss(num_classes=3, pos_weight=1.0)(
        logits,
        targets,
        input_length=128,
        stride=32,
        objectness_valid_mask=valid,
    )
    expected = F.binary_cross_entropy_with_logits(
        torch.zeros(3), torch.zeros(3)
    )
    assert torch.isclose(loss, expected)
    assert parts["n_ignored_obj_cells"] == 1
    loss.backward()
    assert logits.grad is not None
    assert logits.grad[0, 0, 1].item() == 0.0


def test_objectness_mask_refuses_to_hide_positive_cell() -> None:
    logits = torch.zeros(1, 6, 4)
    targets = [torch.tensor([[0.0, 0.40, 0.10]])]
    valid = torch.tensor([True, False, True, True])
    with pytest.raises(ValueError, match="positive cells"):
        Yolo1DLoss(num_classes=3)(
            logits,
            targets,
            input_length=128,
            stride=32,
            objectness_valid_mask=valid,
        )


def test_join_geometry_masks_all_intersecting_grid_cells() -> None:
    geometry = JoinGuardGeometry(
        input_length=65_536,
        source_segment_length=16_384,
        guard_samples_per_side=300,
    )
    valid = geometry.objectness_valid_mask(num_cells=2_048, stride=32)
    assert int((~valid).sum().item()) == 60
    assert geometry.boundaries == (16_384, 32_768, 49_152)


def test_manifest_parity_split_is_group_and_source_disjoint(tmp_path: Path) -> None:
    signal_files = [
        tmp_path / f"val_{stratum}_{group}_p{permutation}.npy"
        for stratum in ("positive", "background")
        for group in range(4)
        for permutation in range(2)
    ]
    dataset = SimpleNamespace(signal_files=signal_files)
    manifest = tmp_path / "manifest.csv"
    rows = []
    for path in signal_files:
        _, stratum, group, _ = path.stem.split("_")
        rows.append(
            {
                "long_id": path.stem,
                "split": "val",
                "stratum": stratum,
                "group_id": group,
                "source_ids": f"{stratum}-source-{group}",
            }
        )
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selection, report, summary = manifest_parity_validation_split(dataset, manifest)
    assert len(selection) == len(report) == 8
    assert summary["cross_partition_source_ids"] == 0
    assert summary["groups"]["selection"] == {"positive": 2, "background": 2}
    assert summary["groups"]["report"] == {"positive": 2, "background": 2}


def test_guard_metrics_trigger_shortcut_alarm() -> None:
    geometry = JoinGuardGeometry(128, 64, 10)
    predictions = [[(0, 0.9, 60.0, 68.0), (0, 0.8, 18.0, 30.0)]]
    ground_truths = [[(0, 18.0, 30.0)]]
    report = guard_aware_development_metrics(
        predictions,
        ground_truths,
        geometry=geometry,
        num_classes=1,
        operating_threshold=0.5,
    )
    assert report["guard"]["prediction_count"] == 1
    assert report["guard"]["predictions_per_join"] == 1.0
    assert report["shortcut_alarm"]["triggered"] is True


def _write_reference_fixture(root: Path) -> None:
    rows = []
    event_counts = {}
    row_counts = {}
    for split, centers in (("train", (0.125, 0.375)), ("val", (0.625, 0.875))):
        (root / split / "signals").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        event_counts[split] = {"2um": len(centers)}
        row_counts[split] = {"positive": len(centers), "background": 0}
        for index, center in enumerate(centers):
            long_id = f"{split}-{index}"
            signal = root / split / "signals" / f"{long_id}.npy"
            label = root / split / "labels" / f"{long_id}.txt"
            np.save(signal, np.linspace(-1, 1, 64, dtype=np.float64))
            label.write_text(f"0 {center} 0.05\n", encoding="utf-8")
            rows.append(
                {
                    "long_id": long_id,
                    "split": split,
                    "stratum": "positive",
                    "group_id": str(index),
                    "source_ids": f"{split}-source-{index}",
                    "signal_sha256": _sha256(signal),
                    "label_sha256": _sha256(label),
                }
            )
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "format": FORMAT,
                "development_only": True,
                "sealed_test_accessed": False,
                "signal_lengths": {"long_sequence": 64, "source_segment": 16},
                "join": {"guard_samples_per_side": 2},
            }
        ),
        encoding="utf-8",
    )
    (root / "dataset-contract.json").write_text(
        json.dumps(
            {
                "development_only": True,
                "sealed_test_accessed": False,
                "splits": ["train", "val"],
            }
        ),
        encoding="utf-8",
    )
    (root / "dataset-manifest.json").write_text(
        json.dumps(
            {
                "audit": {
                    "status": "pass",
                    "row_counts": row_counts,
                    "event_counts": event_counts,
                }
            }
        ),
        encoding="utf-8",
    )
    (root / "release_manifest.json").write_text(
        json.dumps({"status": "immutable_development_reference"}),
        encoding="utf-8",
    )


def test_strict_preflight_accepts_train_val_only_reference(tmp_path: Path) -> None:
    _write_reference_fixture(tmp_path)
    with warnings.catch_warnings(record=True) as warnings_record:
        report = run_pretraining_gate(
            tmp_path,
            mode="strict",
            native_length=64,
            max_long_samples_per_split=1,
        )
    assert report["status"] == "pass"
    assert report["dataset_kind"] == "z8_wave8like_reference"
    assert report["reports"]["z8_wave8like"]["sealed_test_accessed"] is False
    assert not warnings_record
