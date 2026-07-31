from __future__ import annotations

import json
from types import SimpleNamespace

from detseg import run_decim_sweep


def test_run_one_forwards_class_weights_and_latency(monkeypatch) -> None:
    captured = {}

    def fake_call(command):
        captured["command"] = command
        return 0

    monkeypatch.setattr(run_decim_sweep.subprocess, "call", fake_call)
    args = SimpleNamespace(
        epochs=50,
        batch_size=4,
        lr=0.002,
        class_weights="balanced",
        data_dir="dataset",
        output_dir="output",
        native_length=65536,
        amp=False,
        grad_clip_norm=None,
        lr_warmup_epochs=None,
        num_workers=4,
        latency_warmup=20,
        latency_runs=200,
        defer_test=True,
        decim_segment_length=16384,
        data_audit="strict",
        data_audit_max_long_samples=64,
        wandb_offline=False,
        no_wandb=True,
        dry_run=False,
    )

    assert run_decim_sweep._run_one("tcn1d", "yolo", 8, 42, args) == 0
    command = captured["command"]
    for option, expected in (
        ("--class-weights", "balanced"),
        ("--latency-warmup", "20"),
        ("--latency-runs", "200"),
        ("--decim-segment-length", "16384"),
    ):
        position = command.index(option)
        assert command[position + 1] == expected
    assert "--defer-test" in command


def test_deferred_runs_aggregate_without_test_metrics(tmp_path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    for seed in (7, 42, 123):
        (runs / f"run-{seed}.json").write_text(
            json.dumps(
                {
                    "backbone": "tcn1d",
                    "head": "yolo",
                    "dataset": "dataset",
                    "decim_factor": 8,
                    "input_length": 8192,
                    "seed": seed,
                    "best_val_accuracy": 0.4 + seed / 1000,
                    "latency_median_ms": 10.0,
                    "test_status": "deferred",
                }
            )
        )
    run_decim_sweep.aggregate_results(str(tmp_path))
    leaderboard = (tmp_path / "leaderboard.md").read_text()
    assert "held-out test evaluation was deferred" in leaderboard
    assert "| deferred |" in leaderboard
