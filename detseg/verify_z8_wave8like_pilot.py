"""Focused CPU proof for the registered Z8 Wave8-like Swin1D+YOLO pilot."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from detseg.data import YoloSignalDataset, yolo_collate
from detseg.data.z8_wave8like import load_join_guard_geometry
from detseg.losses import Yolo1DLoss
from detseg.models import build_detector
from detseg.preflight_data_gate import run_pretraining_gate


def _representative_indices(dataset: YoloSignalDataset) -> tuple[int, int]:
    positive = None
    background = None
    for index, signal_path in enumerate(dataset.signal_files):
        label_path = dataset.labels_dir / f"{signal_path.stem}.txt"
        if label_path.stat().st_size:
            positive = index if positive is None else positive
        else:
            background = index if background is None else background
        if positive is not None and background is not None:
            return positive, background
    raise ValueError("CPU proof requires at least one positive and one background signal")


def run_cpu_proof(
    dataset_root: str | Path,
    *,
    seed: int = 42,
    steps: int = 5,
) -> dict[str, Any]:
    root = Path(dataset_root)
    preflight = run_pretraining_gate(
        root,
        mode="strict",
        native_length=65_536,
        max_long_samples_per_split=8,
    )
    if preflight["status"] != "pass":
        raise RuntimeError(f"strict dataset preflight failed: {preflight['issues']}")

    torch.manual_seed(seed)
    dataset = YoloSignalDataset(root / "train", augment=False)
    positive_index, background_index = _representative_indices(dataset)
    signals, targets = yolo_collate(
        [dataset[positive_index], dataset[background_index]]
    )
    input_length = int(signals.shape[-1])

    model = build_detector("swin1d", num_classes=3, head="yolo").cpu()
    output = model(signals)
    stride = int(model.stride)
    geometry = load_join_guard_geometry(root)
    if geometry is None or geometry.input_length != input_length:
        raise ValueError("dataset join geometry is missing or inconsistent")
    objectness_valid_mask = geometry.objectness_valid_mask(
        num_cells=int(output.shape[-1]),
        stride=stride,
    )
    loss_fn = Yolo1DLoss(num_classes=3)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    trace: list[float] = []
    part_trace: list[dict[str, float | int]] = []
    model.train()
    for step in range(steps):
        torch.manual_seed(seed + step)
        optimizer.zero_grad(set_to_none=True)
        logits = model(signals)
        loss, parts = loss_fn(
            logits,
            targets,
            input_length=input_length,
            stride=stride,
            objectness_valid_mask=objectness_valid_mask,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at CPU proof step {step}")
        loss.backward()
        gradients_finite = all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )
        if not gradients_finite:
            raise RuntimeError(f"non-finite gradient at CPU proof step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        trace.append(float(loss.detach()))
        part_trace.append(parts)

    final_logits = model(signals)
    final_loss, final_parts = loss_fn(
        final_logits,
        targets,
        input_length=input_length,
        stride=stride,
        objectness_valid_mask=objectness_valid_mask,
    )
    initial_loss = trace[0]
    final_loss_value = float(final_loss.detach())
    overfit_pass = final_loss_value < initial_loss
    status = "pass" if overfit_pass else "fail"
    return {
        "schema_version": 1,
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "particles2snr-z8-v2-wave8like-known3-background-development@v4",
        "dataset_path": str(root),
        "seed": seed,
        "device": "cpu",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "model": {
            "backbone": "swin1d",
            "head": "yolo",
            "num_classes": 3,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "stride": stride,
            "output_shape": list(output.shape),
        },
        "batch": {
            "size": int(signals.shape[0]),
            "positive_index": positive_index,
            "background_index": background_index,
            "positive_targets": int(targets[0].shape[0]),
            "background_targets": int(targets[1].shape[0]),
        },
        "join_guard": {
            **geometry.to_dict(),
            "prediction_cells": int(objectness_valid_mask.numel()),
            "ignored_objectness_cells": int(
                (~objectness_valid_mask).sum().item()
            ),
        },
        "optimization": {
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
            "gradient_clip_norm": 1.0,
            "steps": steps,
            "loss_trace": trace,
            "part_trace": part_trace,
            "initial_loss": initial_loss,
            "final_loss": final_loss_value,
            "final_parts": final_parts,
            "decreased": overfit_pass,
        },
        "preflight": preflight,
        "checks": {
            "strict_preflight": "pass",
            "forward_shape": "pass",
            "finite_loss_and_gradients": "pass",
            "join_guard_mask": "pass",
            "tiny_batch_loss_decrease": "pass" if overfit_pass else "fail",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    report = run_cpu_proof(args.data_dir, seed=args.seed, steps=args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
