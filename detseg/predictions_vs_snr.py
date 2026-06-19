#!/usr/bin/env python3
"""Join P1 prediction exports with event-level SNR and bin detection recall."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _to_float(value: str | float | int | None, default: float = float("nan")) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _to_int(value: str | float | int | None, default: int = -1) -> int:
    try:
        return int(float(value)) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _truthy(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"true", "1", "yes"}


def build_report(
    event_snr_csv: Path,
    predictions_csv: Path,
    *,
    bins: int,
    score_threshold: float,
    bootstrap_iters: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events = _read_csv(event_snr_csv)
    all_predictions = _read_csv(predictions_csv)
    predictions = [
        pred for pred in all_predictions
        if _to_float(pred.get("score"), 0.0) >= score_threshold
    ]

    tp_by_gt = set()
    pred_by_gt: dict[tuple[str, str, int], list[dict[str, str]]] = {}
    false_positives = 0
    pred_tp_flags = []
    for pred in predictions:
        key = (
            pred.get("split", ""),
            pred.get("long_id", ""),
            _to_int(pred.get("matched_gt_line")),
        )
        if _truthy(pred.get("is_true_positive", "")) and key[2] >= 0:
            tp_by_gt.add(key)
            pred_by_gt.setdefault(key, []).append(pred)
            pred_tp_flags.append(1)
        else:
            false_positives += 1
            pred_tp_flags.append(0)

    rows: list[dict[str, Any]] = []
    snr_values = []
    for event in events:
        snr = _to_float(event.get("snr_db"))
        if math.isfinite(snr):
            snr_values.append(snr)
        key = (
            event.get("split", ""),
            event.get("long_id", ""),
            _to_int(event.get("label_line")),
        )
        matched_preds = pred_by_gt.get(key, [])
        best_score = max((_to_float(p.get("score"), 0.0) for p in matched_preds), default=0.0)
        best_iou = max((_to_float(p.get("match_iou"), 0.0) for p in matched_preds), default=0.0)
        rows.append({
            **event,
            "detected": key in tp_by_gt,
            "best_score": best_score,
            "best_match_iou": best_iou,
        })

    if snr_values:
        edges = np.linspace(min(snr_values), max(snr_values), bins + 1)
    else:
        edges = np.asarray([0.0, 1.0])

    rng = np.random.default_rng(seed)
    bin_rows: list[dict[str, Any]] = []
    for i in range(len(edges) - 1):
        left = float(edges[i])
        right = float(edges[i + 1])
        if i == len(edges) - 2:
            in_bin = [
                r for r in rows
                if left <= _to_float(r.get("snr_db")) <= right
            ]
        else:
            in_bin = [
                r for r in rows
                if left <= _to_float(r.get("snr_db")) < right
            ]
        n = len(in_bin)
        tp = sum(1 for r in in_bin if bool(r["detected"]))
        recall_samples = []
        if bootstrap_iters > 0 and n > 0:
            detected = np.asarray([bool(r["detected"]) for r in in_bin], dtype=np.float64)
            for _ in range(bootstrap_iters):
                sample = detected[rng.integers(0, n, size=n)]
                recall_samples.append(float(np.mean(sample)))
        recall_ci_low = (
            float(np.percentile(recall_samples, 2.5))
            if recall_samples else None
        )
        recall_ci_high = (
            float(np.percentile(recall_samples, 97.5))
            if recall_samples else None
        )
        by_class: dict[str, dict[str, int]] = {}
        for r in in_bin:
            cls = str(r.get("class_name", ""))
            item = by_class.setdefault(cls, {"n": 0, "tp": 0})
            item["n"] += 1
            item["tp"] += int(bool(r["detected"]))
        bin_rows.append({
            "bin_idx": i,
            "snr_left": left,
            "snr_right": right,
            "snr_center": (left + right) / 2.0,
            "n_events": n,
            "true_positives": tp,
            "recall": tp / n if n else None,
            "recall_ci_low": recall_ci_low,
            "recall_ci_high": recall_ci_high,
            "by_class": by_class,
        })

    total_events = len(rows)
    total_tp = sum(1 for r in rows if bool(r["detected"]))
    precision_samples = []
    if bootstrap_iters > 0 and pred_tp_flags:
        flags = np.asarray(pred_tp_flags, dtype=np.float64)
        for _ in range(bootstrap_iters):
            sample = flags[rng.integers(0, len(flags), size=len(flags))]
            precision_samples.append(float(np.mean(sample)))
    precision_ci = {
        "low": float(np.percentile(precision_samples, 2.5)) if precision_samples else None,
        "high": float(np.percentile(precision_samples, 97.5)) if precision_samples else None,
    }
    summary = {
        "event_snr_csv": str(event_snr_csv),
        "predictions_csv": str(predictions_csv),
        "score_threshold": score_threshold,
        "source_predictions": len(all_predictions),
        "events": total_events,
        "predictions": len(predictions),
        "true_positives": total_tp,
        "false_positives": false_positives,
        "recall": total_tp / total_events if total_events else 0.0,
        "precision": total_tp / len(predictions) if predictions else 0.0,
        "precision_ci": precision_ci,
        "bootstrap_iters": bootstrap_iters,
        "bins": bin_rows,
    }
    return rows, summary


def first_recall_cross(summary: dict[str, Any], target: float = 0.5) -> dict[str, Any] | None:
    for row in summary.get("bins", []):
        recall = row.get("recall")
        if row.get("n_events", 0) > 0 and recall is not None and recall >= target:
            return {
                "target": target,
                "bin_idx": row["bin_idx"],
                "snr_left": row["snr_left"],
                "snr_right": row["snr_right"],
                "recall": recall,
                "n_events": row["n_events"],
            }
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Join P1 predictions with event SNR.")
    parser.add_argument("--event-snr-csv", type=Path, required=True)
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-events-csv", type=Path, required=True)
    parser.add_argument("--output-bins-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--score-threshold", type=float, default=0.0,
                        help="Filter predictions below this score before matching to SNR.")
    parser.add_argument("--score-thresholds", type=float, nargs="*", default=None,
                        help="Optional additional thresholds to summarize in JSON/MD.")
    parser.add_argument("--bootstrap-iters", type=int, default=0,
                        help="Bootstrap iterations for recall/precision confidence intervals.")
    parser.add_argument("--seed", type=int, default=190503)
    args = parser.parse_args()

    rows, summary = build_report(
        args.event_snr_csv,
        args.predictions_csv,
        bins=args.bins,
        score_threshold=args.score_threshold,
        bootstrap_iters=args.bootstrap_iters,
        seed=args.seed,
    )
    sweep = []
    for idx, threshold in enumerate(args.score_thresholds or []):
        _rows, threshold_summary = build_report(
            args.event_snr_csv,
            args.predictions_csv,
            bins=args.bins,
            score_threshold=threshold,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed + idx + 1,
        )
        sweep.append({
            "score_threshold": threshold,
            "events": threshold_summary["events"],
            "predictions": threshold_summary["predictions"],
            "true_positives": threshold_summary["true_positives"],
            "false_positives": threshold_summary["false_positives"],
            "recall": threshold_summary["recall"],
            "precision": threshold_summary["precision"],
            "precision_ci": threshold_summary["precision_ci"],
            "first_recall_ge_0_5": first_recall_cross(threshold_summary, 0.5),
        })
    summary["score_threshold_sweep"] = sweep
    summary["first_recall_ge_0_5"] = first_recall_cross(summary, 0.5)
    args.output_events_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_bins_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)

    event_fields = list(rows[0].keys()) if rows else []
    with args.output_events_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(rows)
    with args.output_bins_csv.open("w", newline="") as f:
        fieldnames = [
            "bin_idx", "snr_left", "snr_right", "snr_center",
            "n_events", "true_positives", "recall",
            "recall_ci_low", "recall_ci_high", "by_class",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary["bins"])
    with args.output_json.open("w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    lines = [
        "# P1 Predictions vs SNR",
        "",
        f"- events: `{summary['events']}`",
        f"- predictions: `{summary['predictions']}`",
        f"- true positives: `{summary['true_positives']}`",
        f"- false positives: `{summary['false_positives']}`",
        f"- recall: `{summary['recall']:.4f}`",
        f"- precision: `{summary['precision']:.4f}`",
        f"- score threshold: `{summary['score_threshold']:.4f}`",
        f"- bootstrap iterations: `{summary['bootstrap_iters']}`",
        "",
        "| Bin | SNR left | SNR right | Events | TP | Recall | 95% CI |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary["bins"]:
        recall = row["recall"]
        recall_text = "NA" if recall is None else f"{recall:.4f}"
        ci_text = (
            "NA"
            if row.get("recall_ci_low") is None
            else f"[{row['recall_ci_low']:.4f}, {row['recall_ci_high']:.4f}]"
        )
        lines.append(
            f"| {row['bin_idx']} | {row['snr_left']:.4f} | "
            f"{row['snr_right']:.4f} | {row['n_events']} | "
            f"{row['true_positives']} | {recall_text} | {ci_text} |"
        )
    if sweep:
        lines.extend([
            "",
            "## Score Threshold Sweep",
            "",
            "| Score threshold | Predictions | TP | FP | Recall | Precision | First recall >= 0.5 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for item in sweep:
            cross = item["first_recall_ge_0_5"]
            cross_text = (
                "none"
                if cross is None
                else (
                    f"bin {cross['bin_idx']} "
                    f"[{cross['snr_left']:.4f}, {cross['snr_right']:.4f}]"
                )
            )
            lines.append(
                f"| {item['score_threshold']:.4f} | {item['predictions']} | "
                f"{item['true_positives']} | {item['false_positives']} | "
                f"{item['recall']:.4f} | {item['precision']:.4f} | "
                f"{cross_text} |"
            )
    args.output_md.write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "events": summary["events"],
        "predictions": summary["predictions"],
        "true_positives": summary["true_positives"],
        "false_positives": summary["false_positives"],
        "recall": summary["recall"],
        "precision": summary["precision"],
        "json": str(args.output_json),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
