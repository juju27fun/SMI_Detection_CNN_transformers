#!/usr/bin/env python3
"""Choose P1 detection operating thresholds on validation and report test metrics.

This mirrors the P2 calibration reports so P1 and P2 can be compared at the
same background false-positive operating points.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from detseg.data import AdaptiveBandpassDecimate, YoloSignalDataset, yolo_collate  # noqa: E402
from detseg.metrics import (  # noqa: E402
    compute_map1d,
    decode_detr_predictions,
    decode_fcos_predictions,
    decode_predictions,
)
from detseg.models import build_detector, scale_to_budget  # noqa: E402
from detseg.train_detection import _infer_decim_chunk_length  # noqa: E402


SUPPORTS_FINAL_STRIDE = {"fcn1d", "inception1d", "tcn1d", "conv1d_gap"}
KNOWN_CLASS_COUNT = 3


class BackgroundSignalDataset(Dataset):
    """Small inference dataset for no-event .npy files."""

    def __init__(
        self,
        paths: Iterable[pathlib.Path],
        *,
        normalize: bool = True,
        transform=None,
    ) -> None:
        self.paths = [pathlib.Path(path) for path in paths]
        self.normalize = normalize
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        signal = np.load(path).astype(np.float32)
        if signal.ndim != 1:
            raise ValueError(f"Expected 1D signal, got shape {signal.shape} for {path}")
        if self.normalize:
            signal = (signal - float(signal.mean())) / (float(signal.std()) + 1e-8)
        signal_t = torch.from_numpy(signal).unsqueeze(0)
        if self.transform is not None:
            signal_t = self.transform(signal_t)
        return signal_t, torch.zeros((0, 3), dtype=torch.float32)


def _parse_float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _parse_targets(target: torch.Tensor, input_length: int) -> tuple[list, list]:
    known_rows = []
    event_rows = []
    for row in target:
        cid = int(row[0].item())
        center = float(row[1].item())
        width = float(row[2].item())
        left = (center - width / 2.0) * input_length
        right = (center + width / 2.0) * input_length
        if right <= left:
            continue
        event_rows.append((0, left, right))
        if 0 <= cid < KNOWN_CLASS_COUNT:
            known_rows.append((cid, left, right))
    return known_rows, event_rows


def _parse_all_targets(target: torch.Tensor, input_length: int) -> list:
    rows = []
    for row in target:
        cid = int(row[0].item())
        center = float(row[1].item())
        width = float(row[2].item())
        left = (center - width / 2.0) * input_length
        right = (center + width / 2.0) * input_length
        if right > left:
            rows.append((cid, left, right))
    return rows


def _known_preds(preds):
    return [
        [
            (int(cid), float(score), float(left), float(right))
            for cid, score, left, right in sample
            if 0 <= int(cid) < KNOWN_CLASS_COUNT
        ]
        for sample in preds
    ]


def _event_preds(preds):
    return [
        [(0, float(score), float(left), float(right)) for _cid, score, left, right in sample]
        for sample in preds
    ]


def _filter_preds(preds, threshold: float):
    return [
        [pred for pred in sample if float(pred[1]) >= float(threshold)]
        for sample in preds
    ]


def _event_recall_at_iou(preds, gts, iou_thresh: float = 0.5) -> float:
    matched = 0
    total = 0
    for sample_preds, sample_gts in zip(preds, gts):
        used = set()
        total += len(sample_gts)
        for _cid, gt_l, gt_r in sample_gts:
            best_iou = 0.0
            best_idx = None
            for idx, (_pcid, _score, pred_l, pred_r) in enumerate(sample_preds):
                if idx in used:
                    continue
                inter = max(0.0, min(gt_r, pred_r) - max(gt_l, pred_l))
                union = max(gt_r, pred_r) - min(gt_l, pred_l)
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None and best_iou >= iou_thresh:
                used.add(best_idx)
                matched += 1
    return matched / total if total else 0.0


def _metrics_at(collected: dict, threshold: float) -> dict:
    preds = _filter_preds(collected["preds"], threshold)
    known_map = compute_map1d(
        _known_preds(preds),
        collected["known_gts"],
        num_classes=KNOWN_CLASS_COUNT,
        iou_thresholds=(0.5,),
    )
    event_pred_rows = _event_preds(preds)
    event_map = compute_map1d(
        event_pred_rows,
        collected["event_gts"],
        num_classes=1,
        iou_thresholds=(0.5,),
    )
    n_bg = len(collected["background_scores"])
    bg_fp = sum(float(score) >= float(threshold) for score in collected["background_scores"])
    background_prediction_scores = collected.get("background_prediction_scores") or []
    bg_fp_predictions = sum(
        float(score) >= float(threshold)
        for sample_scores in background_prediction_scores
        for score in sample_scores
    )
    return {
        "threshold": float(threshold),
        "known_mAP@0.5": float(known_map["mAP@0.5"]),
        "event_AP@0.5": float(event_map["mAP@0.5"]),
        "event_recall@0.5": _event_recall_at_iou(event_pred_rows, collected["event_gts"]),
        "background_samples": n_bg,
        "background_fp_samples": int(bg_fp),
        "background_fp_predictions": int(bg_fp_predictions),
        "background_fpr": bg_fp / n_bg if n_bg else None,
    }


def _choose_threshold(rows: list[dict], max_background_fpr: float) -> tuple[dict, str]:
    feasible = [
        row for row in rows
        if row["background_fpr"] is not None and row["background_fpr"] <= max_background_fpr
    ]
    if feasible:
        feasible.sort(
            key=lambda row: (
                row["event_recall@0.5"],
                row["event_AP@0.5"],
                row["known_mAP@0.5"],
            ),
            reverse=True,
        )
        return feasible[0], "fpr_constrained"
    rows = list(rows)
    rows.sort(
        key=lambda row: (
            row["background_fpr"] if row["background_fpr"] is not None else 1.0,
            -row["event_recall@0.5"],
        )
    )
    return rows[0], "no_feasible_threshold"


def _load_background_paths(manifest_path: pathlib.Path, split: str, repo_root: pathlib.Path) -> list[pathlib.Path]:
    if manifest_path is None or not manifest_path.is_file():
        return []
    paths: list[pathlib.Path] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("split") != split or row.get("source_kind") != "background":
                continue
            source = pathlib.Path(row["source_path"])
            if not source.is_absolute():
                source = repo_root / source
            if source.is_file():
                paths.append(source)
    return paths


def _runtime_from_run(run: dict, data_dir: pathlib.Path) -> SimpleNamespace:
    input_length = int(run.get("input_length") or 16384)
    return SimpleNamespace(
        backbone=str(run.get("backbone_factory") or run.get("backbone") or "fcn1d"),
        head=str(run.get("head") or "yolo"),
        num_classes=int(run.get("num_classes") or 4),
        final_stride=int(run.get("final_stride") or 32),
        param_budget=run.get("param_budget"),
        param_budget_tolerance=float(run.get("param_budget_tolerance") or 0.2),
        input_length=input_length,
        decim_factor=int(run.get("decim_factor") or 1),
        native_length=int(run.get("native_length") or input_length),
        decim_segment_length=run.get("decim_segment_length"),
        patchtst_pretrained_mode=run.get("patchtst_pretrained_mode") or "linear_probe",
        moment_official_mode=run.get("moment_official_mode") or "linear_probe",
        data_dir=data_dir,
    )


def _build_model(run: dict, checkpoint: pathlib.Path, device: torch.device, runtime: SimpleNamespace):
    backbone_kwargs = (
        {"final_stride": runtime.final_stride}
        if runtime.backbone in SUPPORTS_FINAL_STRIDE
        else {}
    )
    if runtime.backbone == "patchtst_pretrained":
        backbone_kwargs.update(
            {
                "input_length": runtime.input_length,
                "finetune_mode": runtime.patchtst_pretrained_mode,
            }
        )
    if runtime.backbone == "moment_official":
        backbone_kwargs.update(
            {
                "input_length": runtime.input_length,
                "finetune_mode": runtime.moment_official_mode,
            }
        )
    if runtime.param_budget is not None:
        backbone_module, _budget_info = scale_to_budget(
            runtime.backbone,
            target_params=int(runtime.param_budget),
            tolerance=runtime.param_budget_tolerance,
            extra_kwargs=backbone_kwargs,
        )
        model = build_detector(
            runtime.backbone,
            num_classes=runtime.num_classes,
            head=runtime.head,
            backbone_instance=backbone_module,
        )
    else:
        model = build_detector(
            runtime.backbone,
            num_classes=runtime.num_classes,
            head=runtime.head,
            **backbone_kwargs,
        )
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _make_transform(runtime: SimpleNamespace):
    if runtime.decim_factor <= 1:
        return None
    decim_segment_length = runtime.decim_segment_length
    if decim_segment_length is None:
        decim_segment_length = _infer_decim_chunk_length(str(runtime.data_dir), runtime.native_length)
    return AdaptiveBandpassDecimate(
        target_length=runtime.native_length // runtime.decim_factor,
        native_length=runtime.native_length,
        chunk_length=decim_segment_length,
    )


def _make_decoder(model, runtime: SimpleNamespace, min_score: float, nms_iou: float, max_per_signal: int):
    if hasattr(model, "strides"):
        strides = tuple(int(s) for s in model.strides)
    elif hasattr(model, "stride"):
        strides = (int(model.stride),)
    else:
        strides = (int(runtime.final_stride),)
    input_length = runtime.input_length
    if runtime.head == "yolo":
        return lambda out: decode_predictions(
            out,
            input_length=input_length,
            stride=strides[-1],
            num_classes=runtime.num_classes,
            score_thresh=min_score,
            nms_iou=nms_iou,
            max_per_signal=max_per_signal,
        )
    if runtime.head == "fcos":
        return lambda out: decode_fcos_predictions(
            out,
            strides=strides,
            input_length=input_length,
            num_classes=runtime.num_classes,
            score_thresh=min_score,
            nms_iou=nms_iou,
            max_per_signal=max_per_signal,
        )
    if runtime.head == "detr":
        return lambda out: decode_detr_predictions(
            out,
            input_length=input_length,
            num_classes=runtime.num_classes,
            score_thresh=min_score,
            max_per_signal=max_per_signal,
        )
    raise ValueError(f"Unsupported head: {runtime.head}")


def _collect_split_predictions(
    *,
    model,
    loader,
    decode_fn,
    device,
    input_length: int,
    is_background_loader: bool,
) -> dict:
    preds_all = []
    known_gts = []
    event_gts = []
    all_gts = []
    background_scores = []
    background_prediction_scores = []
    background_sample_flags = []
    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(device)
            batch_preds = decode_fn(model(signals))
            preds_all.extend(batch_preds)
            for sample_preds, target in zip(batch_preds, targets):
                known_rows, event_rows = _parse_targets(target, input_length)
                all_rows = _parse_all_targets(target, input_length)
                if is_background_loader:
                    known_rows = []
                    event_rows = []
                    all_rows = []
                known_gts.append(known_rows)
                event_gts.append(event_rows)
                all_gts.append(all_rows)
                is_bg = not event_rows
                background_sample_flags.append(is_bg)
                if is_bg:
                    scores = [float(pred[1]) for pred in sample_preds]
                    background_scores.append(max(scores) if scores else 0.0)
                    background_prediction_scores.append(scores)
    return {
        "preds": preds_all,
        "known_gts": known_gts,
        "event_gts": event_gts,
        "all_gts": all_gts,
        "background_scores": background_scores,
        "background_prediction_scores": background_prediction_scores,
        "background_sample_flags": background_sample_flags,
    }


def _extend_collected(base: dict, extra: dict) -> dict:
    if not base:
        return extra
    for key, value in extra.items():
        base[key].extend(value)
    return base


def collect_predictions(
    run: dict,
    checkpoint: pathlib.Path,
    *,
    data_dir: pathlib.Path,
    background_manifest: pathlib.Path | None,
    split: str,
    min_score: float,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    nms_iou: float,
    max_per_signal: int,
    repo_root: pathlib.Path,
    max_samples: int | None = None,
) -> dict:
    runtime = _runtime_from_run(run, data_dir)
    model = _build_model(run, checkpoint, device, runtime)
    transform = _make_transform(runtime)
    decode_fn = _make_decoder(model, runtime, min_score, nms_iou, max_per_signal)
    split_set = YoloSignalDataset(data_dir / split, augment=False, transform=transform)
    if max_samples is not None:
        split_set.signal_files = split_set.signal_files[:max_samples]
    split_loader = DataLoader(
        split_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=yolo_collate,
    )
    collected = _collect_split_predictions(
        model=model,
        loader=split_loader,
        decode_fn=decode_fn,
        device=device,
        input_length=runtime.input_length,
        is_background_loader=False,
    )
    collected["sample_ids"] = [path.stem for path in split_set.signal_files]
    background_paths = _load_background_paths(background_manifest, split, repo_root)
    if max_samples is not None:
        background_paths = background_paths[:max_samples]
    if background_paths:
        bg_set = BackgroundSignalDataset(background_paths, transform=transform)
        bg_loader = DataLoader(
            bg_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=yolo_collate,
        )
        bg_collected = _collect_split_predictions(
            model=model,
            loader=bg_loader,
            decode_fn=decode_fn,
            device=device,
            input_length=runtime.input_length,
            is_background_loader=True,
        )
        bg_collected["sample_ids"] = [path.stem for path in background_paths]
        collected = _extend_collected(collected, bg_collected)
    return collected


def calibrate_run(
    run_path: pathlib.Path,
    checkpoint_dir: pathlib.Path,
    *,
    data_dir: pathlib.Path,
    background_manifest: pathlib.Path | None,
    thresholds: list[float],
    max_background_fprs: list[float],
    batch_size: int,
    num_workers: int,
    device: torch.device,
    nms_iou: float,
    max_per_signal: int,
    repo_root: pathlib.Path,
    max_samples: int | None = None,
) -> list[dict]:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    checkpoint = checkpoint_dir / f"{run['run_tag']}_best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {run['run_tag']}: {checkpoint}")
    min_score = min(thresholds)
    val = collect_predictions(
        run,
        checkpoint,
        data_dir=data_dir,
        background_manifest=background_manifest,
        split="val",
        min_score=min_score,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        nms_iou=nms_iou,
        max_per_signal=max_per_signal,
        repo_root=repo_root,
        max_samples=max_samples,
    )
    test = collect_predictions(
        run,
        checkpoint,
        data_dir=data_dir,
        background_manifest=background_manifest,
        split="test",
        min_score=min_score,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        nms_iou=nms_iou,
        max_per_signal=max_per_signal,
        repo_root=repo_root,
        max_samples=max_samples,
    )
    val_rows = [_metrics_at(val, threshold) for threshold in thresholds]
    reports = []
    for max_background_fpr in max_background_fprs:
        chosen_val, selection_status = _choose_threshold(val_rows, max_background_fpr)
        chosen_threshold = float(chosen_val["threshold"])
        test_row = _metrics_at(test, chosen_threshold)
        reports.append(
            {
                "run_tag": run["run_tag"],
                "backbone": run.get("backbone"),
                "head": run.get("head"),
                "params": run.get("params"),
                "macs": run.get("macs"),
                "size_mb": run.get("size_mb"),
                "latency_median_ms": run.get("latency_median_ms"),
                "total_training_time_sec": run.get("total_training_time_sec"),
                "max_background_fpr": float(max_background_fpr),
                "selection_status": selection_status,
                "chosen_threshold": chosen_threshold,
                "val_at_threshold": chosen_val,
                "test_at_threshold": test_row,
                "val_sweep": val_rows,
                "background_manifest": str(background_manifest) if background_manifest else None,
            }
        )
    return reports


def _write_csv(path: pathlib.Path, reports: list[dict]) -> None:
    fields = [
        "run_tag",
        "backbone",
        "head",
        "max_background_fpr",
        "selection_status",
        "chosen_threshold",
        "val_known_mAP@0.5",
        "val_event_AP@0.5",
        "val_event_recall@0.5",
        "val_background_fpr",
        "test_known_mAP@0.5",
        "test_event_AP@0.5",
        "test_event_recall@0.5",
        "test_background_fpr",
        "params",
        "macs",
        "size_mb",
        "latency_median_ms",
        "total_training_time_sec",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            val = report["val_at_threshold"]
            test = report["test_at_threshold"]
            writer.writerow(
                {
                    "run_tag": report["run_tag"],
                    "backbone": report.get("backbone"),
                    "head": report.get("head"),
                    "max_background_fpr": report["max_background_fpr"],
                    "selection_status": report["selection_status"],
                    "chosen_threshold": report["chosen_threshold"],
                    "val_known_mAP@0.5": val["known_mAP@0.5"],
                    "val_event_AP@0.5": val["event_AP@0.5"],
                    "val_event_recall@0.5": val["event_recall@0.5"],
                    "val_background_fpr": val["background_fpr"],
                    "test_known_mAP@0.5": test["known_mAP@0.5"],
                    "test_event_AP@0.5": test["event_AP@0.5"],
                    "test_event_recall@0.5": test["event_recall@0.5"],
                    "test_background_fpr": test["background_fpr"],
                    "params": report.get("params"),
                    "macs": report.get("macs"),
                    "size_mb": report.get("size_mb"),
                    "latency_median_ms": report.get("latency_median_ms"),
                    "total_training_time_sec": report.get("total_training_time_sec"),
                }
            )


def _write_markdown(path: pathlib.Path, reports: list[dict]) -> None:
    lines = [
        "# P1 Calibrated Thresholds",
        "",
        "Threshold is selected on validation, then reported on test.",
        "",
        "| Run | Target FPR | Status | Threshold | Val Recall | Val FPR | Test mAP@0.5 | Test Event AP | Test Recall | Test FPR |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        val = report["val_at_threshold"]
        test = report["test_at_threshold"]
        lines.append(
            "| "
            + " | ".join(
                [
                    report["run_tag"],
                    f"{report['max_background_fpr']:.3f}",
                    report["selection_status"],
                    f"{report['chosen_threshold']:.3f}",
                    f"{val['event_recall@0.5']:.3f}",
                    "-" if val["background_fpr"] is None else f"{val['background_fpr']:.3f}",
                    f"{test['known_mAP@0.5']:.3f}",
                    f"{test['event_AP@0.5']:.3f}",
                    f"{test['event_recall@0.5']:.3f}",
                    "-" if test["background_fpr"] is None else f"{test['background_fpr']:.3f}",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--background-manifest", default=None)
    parser.add_argument("--run-tag-regex", default=None)
    parser.add_argument("--thresholds", default="0.01,0.02,0.03,0.04,0.05,0.06,0.08,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    parser.add_argument(
        "--max-background-fpr",
        default="0.05",
        help="Single target FPR or comma-separated targets, e.g. 0.01,0.05,0.1.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-per-signal", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-suffix", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = pathlib.Path(args.runs_dir) if args.runs_dir else output_dir / "runs"
    checkpoint_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else output_dir
    data_dir = pathlib.Path(args.data_dir)
    repo_root = pathlib.Path.cwd()
    background_manifest = pathlib.Path(args.background_manifest) if args.background_manifest else None
    thresholds = _parse_float_list(args.thresholds)
    pattern = re.compile(args.run_tag_regex) if args.run_tag_regex else None
    run_paths = []
    for path in sorted(runs_dir.glob("*.json")):
        if pattern is None:
            run_paths.append(path)
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        if pattern.search(str(run.get("run_tag", ""))):
            run_paths.append(path)
    device = torch.device(args.device)
    max_background_fprs = _parse_float_list(str(args.max_background_fpr))
    reports = []
    for path in run_paths:
        reports.extend(
            calibrate_run(
                path,
                checkpoint_dir,
                data_dir=data_dir,
                background_manifest=background_manifest,
                thresholds=thresholds,
                max_background_fprs=max_background_fprs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
                nms_iou=args.nms_iou,
                max_per_signal=args.max_per_signal,
                repo_root=repo_root,
                max_samples=args.max_samples,
            )
        )
    suffix = str(args.output_suffix)
    (output_dir / f"calibrated_thresholds{suffix}.json").write_text(
        json.dumps(reports, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(output_dir / f"calibrated_thresholds{suffix}.csv", reports)
    _write_markdown(output_dir / f"calibrated_thresholds{suffix}.md", reports)
    print(json.dumps({"status": "ok", "runs": len(reports)}, indent=2))


if __name__ == "__main__":
    main()
