from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from detseg.data.confidence_detection import (
    LedgerWave8ReplayDataset,
    LedgerWave8ReservedNoiseDataset,
    SyntheticSubsetDataset,
)
from detseg.losses import ConfidenceYolo1DLoss
from detseg.train_gradual_detection import _build_replay_dataset, parser


def _write_replay(root: Path, *, positive: bool) -> None:
    root.mkdir()
    (root / "dataset-contract.json").write_text(json.dumps({
        "dataset_id": "fixture@v1",
        "format": "LedgerWave8ReplayManifestV1",
        "long_length": 65_536,
    }))
    event = {
        "class_id": 2, "center": 32_768, "support_start": 31_768,
        "support_end": 33_768,
        "weights": {"presence": 1.0, "class": 0.75, "center": 0.5, "box": 0.25},
    }
    row = {
        "schema": "LedgerWave8ReplayManifestV1", "recipe_id": "recipe-0", "fold": 0,
        "signal_length": 65_536, "events": [event] if positive else [],
        "objectness_policy": "positive_cells_only" if positive else "all_cells_negative_except_masks",
        "masked_intervals": [[16_084, 16_684], [32_468, 33_068], [48_852, 49_452]],
    }
    (root / "fold_0.jsonl").write_text(json.dumps(row) + "\n")


def test_positive_replay_preserves_targets_weights_and_guards(tmp_path: Path, monkeypatch) -> None:
    replay = tmp_path / "replay"
    _write_replay(replay, positive=True)
    monkeypatch.setattr(
        "particles2snr.ledger_wave8like.materialize_recipe",
        lambda *args, **kwargs: np.linspace(-1, 1, 65_536),
    )
    dataset = LedgerWave8ReplayDataset(replay, tmp_path, fold=0)
    signal, target = dataset[0]
    assert signal.shape == (1, 65_536)
    assert abs(float(signal.mean())) < 1e-6
    assert torch.allclose(target.targets, torch.tensor([[2.0, 0.5, 2_000 / 65_536]]))
    assert torch.equal(target.weights, torch.tensor([[1.0, 0.75, 0.5, 0.25]]))
    assert target.objectness_policy == "positive_cells_only"
    assert target.ignored_intervals[1] == (32_468, 33_068)


def test_negative_replay_supervises_only_outside_guards(tmp_path: Path, monkeypatch) -> None:
    replay = tmp_path / "replay"
    _write_replay(replay, positive=False)
    monkeypatch.setattr(
        "particles2snr.ledger_wave8like.materialize_recipe",
        lambda *args, **kwargs: np.arange(65_536, dtype=float),
    )
    _, target = LedgerWave8ReplayDataset(replay, tmp_path, fold=0)[0]
    assert target.objectness_policy == "all_cells_negative"
    logits = torch.zeros((1, 6, 2_048), requires_grad=True)
    loss, parts = ConfidenceYolo1DLoss(3)(
        logits, [target], input_length=65_536, stride=32,
    )
    loss.backward()
    assert parts["n_ignored_obj_cells"] == 60
    assert logits.grad is not None
    assert logits.grad[0, 0, 512] == 0
    assert logits.grad[0, 0, 0] > 0


def test_cli_keeps_historical_replay_default() -> None:
    args = parser().parse_args([
        "--mode", "finetune", "--manifest-root", "ledger",
        "--workspace-root", ".", "--output-dir", "out",
    ])
    assert args.replay_manifest_root is None


def test_replay_builder_uses_historical_dataset_without_new_argument(monkeypatch) -> None:
    sentinel = object()
    monkeypatch.setattr(
        "detseg.train_gradual_detection.SyntheticSubsetDataset",
        lambda *args, **kwargs: sentinel,
    )
    args = SimpleNamespace(
        replay_manifest_root=None, manifest_root=Path("ledger"),
        workspace_root=Path("."), outer_fold=0,
    )
    assert _build_replay_dataset(args) is sentinel
    assert not isinstance(sentinel, SyntheticSubsetDataset)


def test_reserved_noise_is_hash_verified_and_normalized(tmp_path: Path) -> None:
    replay = tmp_path / "replay"
    replay.mkdir()
    noise = tmp_path / "noise.npy"
    np.save(noise, np.linspace(-2, 3, 16_384, dtype=np.float32))
    import hashlib

    digest = hashlib.sha256(noise.read_bytes()).hexdigest()
    rows = [
        {"noise_id": f"noise-{index}", "path": "noise.npy", "sha256": digest}
        for index in range(61)
    ]
    (replay / "noise_reserved.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    dataset = LedgerWave8ReservedNoiseDataset(replay, tmp_path)
    signal, metadata = dataset[0]
    assert signal.shape == (1, 16_384)
    assert abs(float(signal.mean())) < 1e-6
    assert metadata == {
        "source_id": "noise-0", "signal_sha256": digest,
        "kind": "reserved_noise_trace",
    }
