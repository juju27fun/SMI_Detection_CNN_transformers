"""Frozen Swin1D-YOLO experiment for confidence-weighted beads supervision."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from detseg.data import (
    ConfidenceControlDataset,
    ConfidenceDetectionDataset,
    LedgerWave8ReplayDataset,
    LedgerWave8ReservedNoiseDataset,
    SyntheticSubsetDataset,
    confidence_collate,
    control_collate,
)
from detseg.losses import ConfidenceYolo1DLoss
from detseg.metrics import decode_predictions
from detseg.models import build_detector


NUM_CLASSES = 3
SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _loader(dataset, batch_size: int, shuffle: bool, collate, seed: int = SEED):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        collate_fn=collate, generator=generator,
    )


def _amp_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled and device.type == "cuda")


def _run_loss(
    model, loss_fn, loader, device, stride: int, *, optimizer=None,
    synthetic_loader=None, synthetic_weight: float = 0.25,
    amp: bool = True, grad_clip: float = 1.0, max_batches: int | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    synthetic_iter = itertools.cycle(synthetic_loader) if synthetic_loader is not None else None
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch_index, (signals, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            signals = signals.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with _amp_context(device, amp):
                output = model(signals)
                loss, _ = loss_fn(output, targets, input_length=signals.shape[-1], stride=stride)
                if synthetic_iter is not None:
                    synthetic_signals, synthetic_targets = next(synthetic_iter)
                    synthetic_signals = synthetic_signals.to(device)
                    synthetic_output = model(synthetic_signals)
                    synthetic_loss, _ = loss_fn(
                        synthetic_output, synthetic_targets,
                        input_length=synthetic_signals.shape[-1], stride=stride,
                    )
                    loss = loss + synthetic_weight * synthetic_loss
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total += float(loss.detach()); count += 1
    return total / max(count, 1)


def _decode_loader(model, loader, device, stride: int) -> dict[str, list[tuple[int, float, float, float]]]:
    model.eval(); result = {}
    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(device)
            decoded = decode_predictions(
                model(signals), input_length=signals.shape[-1], stride=stride,
                num_classes=NUM_CLASSES, score_thresh=0.01, nms_iou=0.5,
            )
            for target, predictions in zip(targets, decoded):
                result[target.source_id] = predictions
    return result


def _decode_controls(model, loader, device, stride: int) -> tuple[dict[str, list], dict[str, dict]]:
    model.eval(); predictions, metadata = {}, {}
    with torch.no_grad():
        for signals, rows in loader:
            signals = signals.to(device)
            decoded = decode_predictions(
                model(signals), input_length=signals.shape[-1], stride=stride,
                num_classes=NUM_CLASSES, score_thresh=0.01, nms_iou=0.5,
            )
            for row, boxes in zip(rows, decoded):
                predictions[row["source_id"]] = boxes; metadata[row["source_id"]] = row
    return predictions, metadata


def _matched_count(predictions: list[tuple], centers: list[float], threshold: float) -> int:
    available = [box for box in predictions if box[1] >= threshold]
    edges = sorted(
        (abs((box[2] + box[3]) / 2 - center), event_index, box_index)
        for event_index, center in enumerate(centers)
        for box_index, box in enumerate(available)
        if box[2] <= center <= box[3]
    )
    used_events, used_boxes = set(), set()
    for _, event_index, box_index in edges:
        if event_index not in used_events and box_index not in used_boxes:
            used_events.add(event_index); used_boxes.add(box_index)
    return len(used_events)


def select_threshold(
    predictions: dict[str, list], validation_dataset: ConfidenceDetectionDataset,
    control_predictions: dict[str, list], control_metadata: dict[str, dict],
) -> dict[str, Any]:
    events = validation_dataset.events_by_source
    scores = sorted({box[1] for rows in list(predictions.values()) + list(control_predictions.values()) for box in rows}, reverse=True)
    candidates = [1.0, *scores, 0.01]
    rows = []
    for threshold in candidates:
        negative_activations = 0
        for source_id, boxes in control_predictions.items():
            for control in control_metadata[source_id]["controls"]:
                if control["kind"] == "verified_empty_trace":
                    negative_activations += any(box[1] >= threshold for box in boxes)
                elif control["kind"] == "verified_artifact_locus":
                    negative_activations += any(
                        box[1] >= threshold
                        and control["start"] <= (box[2] + box[3]) / 2 <= control["end"]
                        for box in boxes
                    )
        matched = 0; total = 0; proposal_count = 0
        for source_id, boxes in predictions.items():
            centers = [event["center"] for event in events.get(source_id, []) if event["origin"] == "human"]
            matched += _matched_count(boxes, centers, threshold); total += len(centers)
            proposal_count += sum(box[1] >= threshold for box in boxes)
        rows.append({
            "threshold": float(threshold), "negative_activations": int(negative_activations),
            "matched": matched, "total": total, "recall": matched / total if total else 0.0,
            "proposal_count": proposal_count,
        })
    feasible = [row for row in rows if row["negative_activations"] == 0]
    pool = feasible or rows
    selected = max(
        pool,
        key=lambda row: (
            -row["negative_activations"] if not feasible else 0,
            row["recall"], -row["proposal_count"], row["threshold"],
        ),
    )
    return {**selected, "zero_negative_feasible": bool(feasible)}


def _state_dict(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload


def _build_replay_dataset(args: argparse.Namespace):
    if args.replay_manifest_root is None:
        return SyntheticSubsetDataset(args.manifest_root, args.workspace_root, split="train")
    return LedgerWave8ReplayDataset(
        args.replay_manifest_root, args.workspace_root, fold=args.outer_fold,
    )


def pretrain(args: argparse.Namespace) -> None:
    device = _device(args.device); seed_everything()
    train_set = SyntheticSubsetDataset(args.manifest_root, args.workspace_root, split="train")
    val_set = SyntheticSubsetDataset(args.manifest_root, args.workspace_root, split="val", partition="selection")
    train_loader = _loader(train_set, args.batch_size, True, confidence_collate)
    val_loader = _loader(val_set, args.batch_size, False, confidence_collate)
    model = build_detector("swin1d", num_classes=NUM_CLASSES, head="yolo").to(device)
    stride = int(model.stride)
    loss_fn = ConfidenceYolo1DLoss(NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best, best_state, history = float("inf"), None, []
    for epoch in range(args.epochs):
        train_loss = _run_loss(model, loss_fn, train_loader, device, stride, optimizer=optimizer, amp=args.amp, max_batches=args.max_batches)
        val_loss = _run_loss(model, loss_fn, val_loader, device, stride, amp=args.amp, max_batches=args.max_batches)
        scheduler.step(); history.append({"epoch": epoch + 1, "train/loss": train_loss, "val/loss": val_loss})
        if val_loss < best:
            best, best_state = val_loss, copy.deepcopy(model.state_dict())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.output_dir / "synthetic_pretrain_best.pth")
    (args.output_dir / "run.json").write_text(json.dumps({
        "schema_version": 1, "mode": "pretrain", "seed": SEED,
        "architecture": "swin1d+yolo", "epochs": args.epochs,
        "batch_size": args.batch_size, "best_val_loss": best, "history": history,
        "input_length": 65536, "final_stride": stride,
    }, indent=2) + "\n")


def finetune(args: argparse.Namespace) -> None:
    if args.outer_fold not in range(5) or args.init_checkpoint is None:
        raise ValueError("finetune requires --outer-fold 0..4 and --init-checkpoint")
    device = _device(args.device); seed_everything()
    train_set = ConfidenceDetectionDataset(args.manifest_root, args.workspace_root, outer_fold=args.outer_fold, role="train", augment=True)
    val_set = ConfidenceDetectionDataset(args.manifest_root, args.workspace_root, outer_fold=args.outer_fold, role="validation")
    test_set = ConfidenceDetectionDataset(args.manifest_root, args.workspace_root, outer_fold=args.outer_fold, role="test")
    replay_set = _build_replay_dataset(args)
    controls = ConfidenceControlDataset(args.manifest_root, args.workspace_root, excluded_fold=args.outer_fold)
    train_loader = _loader(train_set, args.batch_size, True, confidence_collate)
    val_loader = _loader(val_set, args.batch_size, False, confidence_collate)
    test_loader = _loader(test_set, args.batch_size, False, confidence_collate)
    replay_loader = _loader(replay_set, args.synthetic_batch_size, True, confidence_collate)
    control_loader = _loader(controls, args.batch_size, False, control_collate)
    model = build_detector("swin1d", num_classes=NUM_CLASSES, head="yolo").to(device)
    model.load_state_dict(_state_dict(args.init_checkpoint), strict=True)
    stride = int(model.stride)
    loss_fn = ConfidenceYolo1DLoss(NUM_CLASSES, class_weights=train_set.effective_class_weights()).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-5, "weight_decay": 1e-4},
        {"params": model.head.parameters(), "lr": 1e-4, "weight_decay": 1e-4},
    ])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs - 2, 1))
    best_key, best_state, best_selection, stale, history = None, None, None, 0, []
    for epoch in range(args.epochs):
        if epoch < 2:
            factor = (epoch + 1) / 2
            optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = 1e-5 * factor, 1e-4 * factor
        train_loss = _run_loss(
            model, loss_fn, train_loader, device, stride, optimizer=optimizer,
            synthetic_loader=replay_loader, synthetic_weight=0.25,
            amp=args.amp, max_batches=args.max_batches,
        )
        val_loss = _run_loss(model, loss_fn, val_loader, device, stride, amp=args.amp, max_batches=args.max_batches)
        val_predictions = _decode_loader(model, val_loader, device, stride)
        control_predictions, control_metadata = _decode_controls(model, control_loader, device, stride)
        selection = select_threshold(val_predictions, val_set, control_predictions, control_metadata)
        key = (selection["zero_negative_feasible"], selection["recall"], -selection["proposal_count"], selection["threshold"])
        history.append({"epoch": epoch + 1, "train/loss": train_loss, "val/loss": val_loss, "selection": selection})
        if best_key is None or key > best_key:
            best_key, best_state, best_selection, stale = key, copy.deepcopy(model.state_dict()), selection, 0
        else:
            stale += 1
        if epoch >= 2:
            cosine.step()
        if stale >= 5:
            break
    model.load_state_dict(best_state)
    test_predictions = _decode_loader(model, test_loader, device, stride)
    corpus_set = ConfidenceDetectionDataset(
        args.manifest_root, args.workspace_root, outer_fold=args.outer_fold,
        role="corpus_inference",
    )
    corpus_predictions = _decode_loader(
        model, _loader(corpus_set, args.batch_size, False, confidence_collate),
        device, stride,
    )
    held_controls = ConfidenceControlDataset(
        args.manifest_root, args.workspace_root, included_fold=args.outer_fold,
        kinds=("verified_empty_trace", "verified_artifact_locus", "joined_event_control"),
    )
    held_loader = _loader(held_controls, args.batch_size, False, control_collate)
    held_predictions, held_metadata = _decode_controls(model, held_loader, device, stride)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.output_dir / f"fold_{args.outer_fold}_best.pth")
    result_payload = {
        "schema_version": 1, "mode": "finetune", "outer_fold": args.outer_fold,
        "inner_validation_fold": (args.outer_fold + 1) % 5, "seed": SEED,
        "architecture": "swin1d+yolo", "best_selection": best_selection,
        "history": history, "test_predictions": test_predictions,
        "corpus_predictions": corpus_predictions,
        "held_control_predictions": held_predictions, "held_control_metadata": held_metadata,
        "input_length": 16384, "final_stride": stride,
    }
    if isinstance(replay_set, LedgerWave8ReplayDataset):
        reserved_noise = LedgerWave8ReservedNoiseDataset(
            args.replay_manifest_root, args.workspace_root,
        )
        reserved_predictions, reserved_metadata = _decode_controls(
            model,
            _loader(reserved_noise, args.batch_size, False, control_collate),
            device,
            stride,
        )
        result_payload["replay"] = {
            "dataset_id": replay_set.dataset_id,
            "contract_sha256": replay_set.contract_sha256,
            "fold": args.outer_fold,
            "recipes": len(replay_set),
        }
        result_payload["reserved_noise_predictions"] = reserved_predictions
        result_payload["reserved_noise_metadata"] = reserved_metadata
    (args.output_dir / f"fold_{args.outer_fold}.json").write_text(
        json.dumps(result_payload, indent=2) + "\n"
    )


def evaluate_control(args: argparse.Namespace) -> None:
    if args.outer_fold not in range(5) or args.init_checkpoint is None:
        raise ValueError("evaluate-control requires --outer-fold 0..4 and --init-checkpoint")
    device = _device(args.device); seed_everything()
    val_set = ConfidenceDetectionDataset(args.manifest_root, args.workspace_root, outer_fold=args.outer_fold, role="validation")
    test_set = ConfidenceDetectionDataset(args.manifest_root, args.workspace_root, outer_fold=args.outer_fold, role="test")
    corpus_set = ConfidenceDetectionDataset(args.manifest_root, args.workspace_root, outer_fold=args.outer_fold, role="corpus_inference")
    controls = ConfidenceControlDataset(args.manifest_root, args.workspace_root, excluded_fold=args.outer_fold)
    held_controls = ConfidenceControlDataset(
        args.manifest_root, args.workspace_root, included_fold=args.outer_fold,
        kinds=("verified_empty_trace", "verified_artifact_locus", "joined_event_control"),
    )
    model = build_detector("swin1d", num_classes=NUM_CLASSES, head="yolo").to(device)
    model.load_state_dict(_state_dict(args.init_checkpoint), strict=True)
    stride = int(model.stride)
    val_predictions = _decode_loader(model, _loader(val_set, args.batch_size, False, confidence_collate), device, stride)
    control_predictions, control_metadata = _decode_controls(model, _loader(controls, args.batch_size, False, control_collate), device, stride)
    selection = select_threshold(val_predictions, val_set, control_predictions, control_metadata)
    test_predictions = _decode_loader(model, _loader(test_set, args.batch_size, False, confidence_collate), device, stride)
    corpus_predictions = _decode_loader(model, _loader(corpus_set, args.batch_size, False, confidence_collate), device, stride)
    held_predictions, held_metadata = _decode_controls(model, _loader(held_controls, args.batch_size, False, control_collate), device, stride)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"control_fold_{args.outer_fold}.json").write_text(json.dumps({
        "schema_version": 1, "mode": "synthetic_only_control", "outer_fold": args.outer_fold,
        "selection": selection, "test_predictions": test_predictions,
        "corpus_predictions": corpus_predictions,
        "held_control_predictions": held_predictions, "held_control_metadata": held_metadata,
        "input_length": 16384, "final_stride": stride,
    }, indent=2) + "\n")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=("pretrain", "finetune", "evaluate-control"), required=True)
    result.add_argument("--manifest-root", type=Path, required=True)
    result.add_argument("--workspace-root", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--outer-fold", type=int)
    result.add_argument("--init-checkpoint", type=Path)
    result.add_argument("--epochs", type=int)
    result.add_argument("--batch-size", type=int, default=16)
    result.add_argument("--synthetic-batch-size", type=int, default=8)
    result.add_argument("--replay-manifest-root", type=Path)
    result.add_argument("--device", default="auto")
    result.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    result.add_argument("--max-batches", type=int)
    return result


def main() -> None:
    args = parser().parse_args()
    args.workspace_root = args.workspace_root.resolve(); args.manifest_root = args.manifest_root.resolve()
    if args.replay_manifest_root is not None:
        if args.mode != "finetune":
            raise ValueError("--replay-manifest-root is only valid in finetune mode")
        args.replay_manifest_root = args.replay_manifest_root.resolve()
    if args.epochs is None:
        args.epochs = 50 if args.mode == "pretrain" else 20
    started = time.time()
    {"pretrain": pretrain, "finetune": finetune, "evaluate-control": evaluate_control}[args.mode](args)
    print(f"completed {args.mode} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
