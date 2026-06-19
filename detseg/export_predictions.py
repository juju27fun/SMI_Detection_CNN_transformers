#!/usr/bin/env python3
"""Export P1 detection predictions to a CSV that can be joined with SNR.

The script is inference-only: it never trains and never modifies the dataset.
It currently targets YOLO-head checkpoints because those are the checkpoints
needed for the P1 replace/SNR threshold transfer smoke.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

P1_ROOT = Path(__file__).resolve().parents[1]
if str(P1_ROOT) not in sys.path:
    sys.path.insert(0, str(P1_ROOT))

from detseg.data import AdaptiveBandpassDecimate, YoloSignalDataset  # noqa: E402
from detseg.metrics.decode import decode_predictions  # noqa: E402
from detseg.models import build_detector  # noqa: E402


CLASS_NAMES = ["2um", "4um", "10um"]


def _load_class_names(dataset_dir: Path) -> list[str]:
    yaml_path = dataset_dir / "dataset.yaml"
    if not yaml_path.is_file():
        return list(CLASS_NAMES)
    meta = _load_yaml(yaml_path)
    names = meta.get("names")
    if not isinstance(names, list) or not names:
        return list(CLASS_NAMES)
    class_names = [str(name) for name in names]
    nc = meta.get("nc")
    if nc is not None and int(nc) != len(class_names):
        raise ValueError(
            f"dataset.yaml nc={nc} but names has {len(class_names)} entries"
        )
    return class_names
SUPPORTS_FINAL_STRIDE = {"fcn1d", "inception1d", "tcn1d", "conv1d_gap"}
PROJECT_DECIM_CHECKPOINT_FINAL_STRIDE = 32


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return data


def _parse_labels(path: Path, signal_len: int) -> list[dict[str, Any]]:
    labels: list[dict[str, Any]] = []
    if not path.is_file():
        return labels
    with path.open() as f:
        for line_idx, raw in enumerate(f):
            parts = raw.strip().split()
            if len(parts) != 3:
                continue
            try:
                cid = int(parts[0])
                center = float(parts[1])
                width = float(parts[2])
            except ValueError:
                continue
            left = max(0.0, min(float(signal_len), (center - width / 2.0) * signal_len))
            right = max(0.0, min(float(signal_len), (center + width / 2.0) * signal_len))
            if right > left:
                labels.append({
                    "line_idx": line_idx,
                    "class_id": cid,
                    "left": left,
                    "right": right,
                })
    return labels


def _iou(left_a: float, right_a: float, left_b: float, right_b: float) -> float:
    inter = max(0.0, min(right_a, right_b) - max(left_a, left_b))
    union = max(0.0, right_a - left_a) + max(0.0, right_b - left_b) - inter
    return float(inter / union) if union > 0 else 0.0


def _match_predictions(
    preds: list[tuple[int, float, float, float]],
    gts: list[dict[str, Any]],
    *,
    iou_threshold: float,
    class_names: list[str],
) -> list[dict[str, Any]]:
    order = sorted(range(len(preds)), key=lambda i: preds[i][1], reverse=True)
    used_gt: set[int] = set()
    rows: list[dict[str, Any]] = []
    for pred_idx in order:
        pred_class, score, left, right = preds[pred_idx]
        best_idx = None
        best_iou = 0.0
        for gt_idx, gt in enumerate(gts):
            if gt_idx in used_gt:
                continue
            iou = _iou(left, right, float(gt["left"]), float(gt["right"]))
            if iou > best_iou:
                best_idx = gt_idx
                best_iou = iou
        matched = (
            best_idx is not None
            and best_iou >= iou_threshold
            and int(gts[best_idx]["class_id"]) == int(pred_class)
        )
        if matched:
            used_gt.add(int(best_idx))
            gt = gts[int(best_idx)]
            matched_gt_line = gt["line_idx"]
            matched_gt_class = gt["class_id"]
        else:
            matched_gt_line = ""
            matched_gt_class = ""
        rows.append({
            "prediction_idx": pred_idx,
            "pred_class": int(pred_class),
            "pred_class_name": (
                class_names[int(pred_class)]
                if 0 <= int(pred_class) < len(class_names) else str(pred_class)
            ),
            "score": float(score),
            "left": float(left),
            "right": float(right),
            "matched_gt_line": matched_gt_line,
            "matched_gt_class": matched_gt_class,
            "match_iou": float(best_iou),
            "is_true_positive": bool(matched),
        })
    return rows


def _infer_decim_segment_length(dataset_dir: Path, native_length: int) -> int | None:
    meta_path = dataset_dir / "dataset.yaml"
    if not meta_path.is_file():
        return None
    meta = _load_yaml(meta_path)
    source_segment = (meta.get("signal_lengths") or {}).get("source_segment")
    if source_segment is None:
        return None
    source_segment = int(source_segment)
    if 0 < source_segment < native_length and native_length % source_segment == 0:
        return source_segment
    return None


def _infer_checkpoint_decim_factor(checkpoint: Path) -> int | None:
    match = re.search(r"(?:^|[-_])D([0-9]+)(?:[-_.]|$)", checkpoint.name)
    if not match:
        return None
    decim_factor = int(match.group(1))
    return decim_factor if decim_factor > 1 else None


def _validate_checkpoint_runtime_args(args) -> list[str]:
    warnings: list[str] = []
    expected_decim = _infer_checkpoint_decim_factor(Path(args.checkpoint))
    if expected_decim is not None and int(args.decim_factor) != expected_decim:
        warnings.append(
            f"checkpoint name suggests decim_factor={expected_decim}, "
            f"but --decim-factor={args.decim_factor}"
        )
    if (
        expected_decim is not None
        and args.backbone in SUPPORTS_FINAL_STRIDE
        and int(args.final_stride) != PROJECT_DECIM_CHECKPOINT_FINAL_STRIDE
    ):
        warnings.append(
            "project decimated YOLO checkpoints use "
            f"final_stride={PROJECT_DECIM_CHECKPOINT_FINAL_STRIDE}, "
            f"but --final-stride={args.final_stride}"
        )
    if warnings and not args.allow_checkpoint_parameter_mismatch:
        details = "; ".join(warnings)
        raise ValueError(
            "Checkpoint/runtime parameter mismatch: "
            f"{details}. Pass --allow-checkpoint-parameter-mismatch only for "
            "intentional compatibility experiments."
        )
    return warnings


def _build_model(args, device: torch.device) -> torch.nn.Module:
    backbone_kwargs = (
        {"final_stride": args.final_stride}
        if args.backbone in SUPPORTS_FINAL_STRIDE
        else {}
    )
    model = build_detector(
        args.backbone,
        num_classes=args.num_classes,
        head="yolo",
        **backbone_kwargs,
    ).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.train(False)
    return model


def export_predictions(args) -> dict[str, Any]:
    device = torch.device(args.device)
    dataset_dir = Path(args.data_dir)
    class_names = _load_class_names(dataset_dir)
    if args.num_classes is None:
        args.num_classes = len(class_names)
    elif int(args.num_classes) != len(class_names):
        raise ValueError(
            f"--num-classes={args.num_classes} but dataset.yaml names has "
            f"{len(class_names)} entries"
        )
    parameter_warnings = _validate_checkpoint_runtime_args(args)
    transform = None
    if args.decim_factor > 1:
        decim_segment_length = (
            args.decim_segment_length
            if args.decim_segment_length is not None
            else _infer_decim_segment_length(dataset_dir, args.native_length)
        )
        transform = AdaptiveBandpassDecimate(
            target_length=args.native_length // args.decim_factor,
            native_length=args.native_length,
            chunk_length=decim_segment_length,
        )
    model = _build_model(args, device)
    stride = int(getattr(model, "stride", args.final_stride))

    rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []
    n_samples = 0
    n_predictions = 0
    n_tp = 0
    n_gt = 0

    for split in args.splits:
        split_root = dataset_dir / split
        dataset = YoloSignalDataset(split_root, augment=False, transform=transform)
        max_samples = len(dataset) if args.max_samples is None else min(len(dataset), args.max_samples)
        for idx in range(max_samples):
            signal, _targets = dataset[idx]
            long_id = dataset.signal_files[idx].stem
            label_path = split_root / "labels" / f"{long_id}.txt"
            input_length = int(signal.shape[-1])
            gts = _parse_labels(label_path, input_length)
            with torch.no_grad():
                out = model(signal.unsqueeze(0).to(device))
            preds = decode_predictions(
                out,
                input_length=input_length,
                stride=stride,
                num_classes=args.num_classes,
                score_thresh=args.score_thresh,
                nms_iou=args.nms_iou,
                max_per_signal=args.max_per_signal,
            )[0]
            matched_rows = _match_predictions(
                preds,
                gts,
                iou_threshold=args.match_iou,
                class_names=class_names,
            )
            for gt in gts:
                gt_rows.append({
                    "split": split,
                    "long_id": long_id,
                    "gt_line": int(gt["line_idx"]),
                    "gt_class": int(gt["class_id"]),
                    "gt_class_name": (
                        class_names[int(gt["class_id"])]
                        if 0 <= int(gt["class_id"]) < len(class_names)
                        else str(gt["class_id"])
                    ),
                    "gt_left": float(gt["left"]),
                    "gt_right": float(gt["right"]),
                })
            for row in matched_rows:
                rows.append({
                    "split": split,
                    "long_id": long_id,
                    **row,
                })
            n_samples += 1
            n_predictions += len(matched_rows)
            n_tp += sum(1 for row in matched_rows if row["is_true_positive"])
            n_gt += len(gts)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    pred_fields = [
        "split", "long_id", "prediction_idx", "pred_class",
        "pred_class_name", "score", "left", "right",
        "matched_gt_line", "matched_gt_class", "match_iou",
        "is_true_positive",
    ]
    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pred_fields)
        writer.writeheader()
        writer.writerows(rows)
    if args.output_gt_csv:
        args.output_gt_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_gt_csv.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "split", "long_id", "gt_line", "gt_class", "gt_class_name",
                    "gt_left", "gt_right",
                ],
            )
            writer.writeheader()
            writer.writerows(gt_rows)
    summary = {
        "data_dir": str(dataset_dir),
        "checkpoint": str(args.checkpoint),
        "backbone": args.backbone,
        "head": "yolo",
        "device": str(device),
        "num_classes": int(args.num_classes),
        "class_names": class_names,
        "splits": args.splits,
        "samples": n_samples,
        "ground_truths": n_gt,
        "predictions": n_predictions,
        "true_positives": n_tp,
        "precision_at_match_iou": n_tp / n_predictions if n_predictions else 0.0,
        "recall_at_match_iou": n_tp / n_gt if n_gt else 0.0,
        "score_thresh": args.score_thresh,
        "nms_iou": args.nms_iou,
        "match_iou": args.match_iou,
        "decim_factor": args.decim_factor,
        "native_length": args.native_length,
        "final_stride": args.final_stride,
        "checkpoint_parameter_warnings": parameter_warnings,
    }
    with args.output_json.open("w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO P1 predictions to CSV.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-gt-csv", type=Path, default=None)
    parser.add_argument("--backbone", default="conv1d_gap")
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--final-stride", type=int, default=32)
    parser.add_argument("--native-length", type=int, default=65536)
    parser.add_argument("--decim-factor", type=int, default=1)
    parser.add_argument("--decim-segment-length", type=int, default=None)
    parser.add_argument("--score-thresh", type=float, default=0.3)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--max-per-signal", type=int, default=50)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--allow-checkpoint-parameter-mismatch",
        action="store_true",
        help=(
            "Bypass checkpoint-name/runtime parameter checks. Use only for "
            "intentional compatibility experiments."
        ),
    )
    args = parser.parse_args()
    try:
        summary = export_predictions(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
