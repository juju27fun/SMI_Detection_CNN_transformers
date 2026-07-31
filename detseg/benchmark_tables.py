"""Shared benchmark summary and leaderboard writers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import csv
import json
import math
import pathlib
import statistics
from typing import Callable


@dataclass(frozen=True)
class BenchmarkTableSpec:
    title: str
    group_col: str
    aggregate_filename: str
    sort_metric: str
    sort_ascending: bool
    per_run_cols: tuple[str, ...]
    numeric_cols: tuple[str, ...]
    leaderboard_cols: tuple[tuple[str, str], ...]
    header_label: str
    sorted_by_text: str
    group_label: str


def _fmt_metric(row, key: str) -> str:
    mean = row.get(f"{key}_mean")
    std = row.get(f"{key}_std")
    if mean is None or mean != mean:
        return "N/A"
    if std is not None and std == std:
        return f"{mean:.3f} +/- {std:.3f}"
    return f"{mean:.3f}"


def _fmt_int_like(value) -> str:
    if value is None or value != value:
        return "N/A"
    return f"{int(value):,}"


def _load_records(runs_dir: pathlib.Path) -> list[dict]:
    records = []
    for jf in sorted(runs_dir.glob("*.json")):
        with jf.open() as f:
            records.append(json.load(f))
    return records


def aggregate_results(output_dir: str, spec: BenchmarkTableSpec) -> None:
    """Load run JSONs and write summary CSVs plus a Markdown leaderboard."""
    try:
        import pandas as pd
    except ImportError:
        _aggregate_results_no_pandas(output_dir, spec)
        return

    out = pathlib.Path(output_dir)
    runs_dir = out / "runs"
    if not runs_dir.exists():
        print(f"No runs directory at {runs_dir}, nothing to aggregate.")
        return

    records = _load_records(runs_dir)
    if not records:
        print("No JSON result files found.")
        return

    df = pd.DataFrame(records)
    per_run_cols = [c for c in spec.per_run_cols if c in df.columns]
    per_run_df = df[per_run_cols].sort_values(
        [c for c in (spec.group_col, "seed") if c in per_run_cols]
    )
    per_run_csv = out / "summary.csv"
    per_run_df.to_csv(per_run_csv, index=False)
    print(f"\nPer-run summary written to {per_run_csv}")
    print(per_run_df.to_string(index=False))

    numeric_cols = [c for c in spec.numeric_cols if c in df.columns]
    rows = []
    for group_value, grp in df.groupby(spec.group_col):
        row = {spec.group_col: group_value, "num_seeds": len(grp)}
        for c in numeric_cols:
            row[f"{c}_mean"] = round(float(grp[c].mean()), 4)
            if len(grp) > 1:
                row[f"{c}_std"] = round(float(grp[c].std()), 4)
        rows.append(row)

    agg_df = pd.DataFrame(rows)
    sort_col = f"{spec.sort_metric}_mean"
    if sort_col in agg_df.columns:
        agg_df = agg_df.sort_values(sort_col, ascending=spec.sort_ascending)
    agg_csv = out / spec.aggregate_filename
    agg_df.to_csv(agg_csv, index=False)
    print(f"\nAggregated summary written to {agg_csv}")

    leaderboard_path = out / "leaderboard.md"
    _write_leaderboard(agg_df, df, spec, leaderboard_path)
    print(f"Leaderboard written to {leaderboard_path}")


def _float_or_none(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


def _write_csv(path: pathlib.Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in cols})


def _aggregate_results_no_pandas(output_dir: str, spec: BenchmarkTableSpec) -> None:
    out = pathlib.Path(output_dir)
    runs_dir = out / "runs"
    if not runs_dir.exists():
        print(f"No runs directory at {runs_dir}, nothing to aggregate.")
        return

    records = _load_records(runs_dir)
    if not records:
        print("No JSON result files found.")
        return

    per_run_cols = [
        col for col in spec.per_run_cols if any(col in record for record in records)
    ]
    per_run_rows = sorted(
        ({col: record.get(col) for col in per_run_cols} for record in records),
        key=lambda row: (str(row.get(spec.group_col, "")), int(row.get("seed") or 0)),
    )
    per_run_csv = out / "summary.csv"
    _write_csv(per_run_csv, per_run_rows, per_run_cols)
    print(f"\nPer-run summary written to {per_run_csv}")

    numeric_cols = [
        col for col in spec.numeric_cols if any(col in record for record in records)
    ]
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(str(record.get(spec.group_col)), []).append(record)

    agg_rows = []
    for group_value, group_records in groups.items():
        row = {spec.group_col: group_value, "num_seeds": len(group_records)}
        for col in numeric_cols:
            values = [
                value
                for value in (_float_or_none(record.get(col)) for record in group_records)
                if value is not None
            ]
            if not values:
                continue
            row[f"{col}_mean"] = round(statistics.mean(values), 4)
            if len(values) > 1:
                row[f"{col}_std"] = round(statistics.stdev(values), 4)
        agg_rows.append(row)

    sort_col = f"{spec.sort_metric}_mean"
    agg_rows.sort(
        key=lambda row: row.get(sort_col, float("inf") if spec.sort_ascending else float("-inf")),
        reverse=not spec.sort_ascending,
    )
    agg_cols = [spec.group_col, "num_seeds"]
    for col in numeric_cols:
        agg_cols.append(f"{col}_mean")
        if any(f"{col}_std" in row for row in agg_rows):
            agg_cols.append(f"{col}_std")
    agg_csv = out / spec.aggregate_filename
    _write_csv(agg_csv, agg_rows, agg_cols)
    print(f"\nAggregated summary written to {agg_csv}")

    leaderboard_path = out / "leaderboard.md"
    with leaderboard_path.open("w", encoding="utf-8") as f:
        f.write(f"# {spec.title}\n\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write(
            f"Runs: {len(records)} | {spec.header_label}: {len(groups)} | "
            f"Seeds per {spec.group_label}: {max(len(v) for v in groups.values())}\n\n"
        )
        f.write(f"{spec.sorted_by_text}\n\n")
        headers = ["Rank", spec.group_label.title(), *[h for h, _ in spec.leaderboard_cols]]
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for rank, row in enumerate(agg_rows, 1):
            values = [str(rank), str(row[spec.group_col])]
            for _header, key in spec.leaderboard_cols:
                if key in {"params", "macs"}:
                    values.append(_fmt_int_like(row.get(f"{key}_mean")))
                else:
                    values.append(_fmt_metric(row, key))
            f.write("| " + " | ".join(values) + " |\n")
        f.write("\n")
    print(f"Leaderboard written to {leaderboard_path}")


def _write_leaderboard(df, records_df, spec: BenchmarkTableSpec, path: pathlib.Path) -> None:
    with path.open("w") as f:
        f.write(f"# {spec.title}\n\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write(
            f"Runs: {len(records_df)} | {spec.header_label}: "
            f"{records_df[spec.group_col].nunique()} | "
        )
        f.write(
            f"Seeds per {spec.group_label}: "
            f"{records_df.groupby(spec.group_col).size().max()}\n\n"
        )
        f.write(f"{spec.sorted_by_text}\n\n")
        headers = ["Rank", spec.group_label.title(), *[h for h, _ in spec.leaderboard_cols]]
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for rank, (_, row) in enumerate(df.iterrows(), 1):
            values = [str(rank), str(row[spec.group_col])]
            for _header, key in spec.leaderboard_cols:
                if key in {"params", "macs"}:
                    values.append(_fmt_int_like(row.get(f"{key}_mean")))
                else:
                    values.append(_fmt_metric(row, key))
            f.write("| " + " | ".join(values) + " |\n")
        f.write("\n")


DETECTION_SPEC = BenchmarkTableSpec(
    title="Detection Benchmark Leaderboard",
    group_col="backbone",
    aggregate_filename="summary_by_backbone.csv",
    sort_metric="test_mAP@0.5",
    sort_ascending=False,
    per_run_cols=(
        "backbone", "seed", "params", "macs", "size_mb",
        "latency_median_ms", "peak_ram_mb", "best_val_accuracy", "best_epoch",
        "test_mAP@0.3", "test_mAP@0.5", "test_mAP@0.7", "test_mAP_mean",
        "total_training_time_sec",
    ),
    numeric_cols=(
        "params", "macs", "size_mb", "latency_median_ms", "peak_ram_mb",
        "best_val_accuracy", "test_mAP@0.3", "test_mAP@0.5",
        "test_mAP@0.7", "test_mAP_mean", "total_training_time_sec",
    ),
    leaderboard_cols=(
        ("Params", "params"), ("MACs", "macs"), ("mAP@0.3", "test_mAP@0.3"),
        ("mAP@0.5", "test_mAP@0.5"), ("mAP@0.7", "test_mAP@0.7"),
        ("Latency (ms)", "latency_median_ms"), ("Size (MB)", "size_mb"),
    ),
    header_label="Backbones",
    sorted_by_text="Sorted by test mAP@0.5 (mean across seeds).",
    group_label="backbone",
)


SEGMENTATION_SPEC = BenchmarkTableSpec(
    title="Segmentation Benchmark Leaderboard",
    group_col="model",
    aggregate_filename="summary_by_model.csv",
    sort_metric="test_mIoU",
    sort_ascending=False,
    per_run_cols=(
        "model", "seed", "params", "macs", "size_mb",
        "param_budget", "budget_params_actual", "budget_knob", "budget_converged",
        "latency_median_ms", "peak_ram_mb", "best_val_accuracy", "best_epoch",
        "test_mIoU", "test_dice_mean", "test_pixel_acc", "test_boundary_f1",
        "test_mAP@0.5", "total_training_time_sec",
    ),
    numeric_cols=(
        "params", "macs", "size_mb", "latency_median_ms", "peak_ram_mb",
        "param_budget", "budget_params_actual", "best_val_accuracy",
        "test_mIoU", "test_dice_mean", "test_pixel_acc", "test_boundary_f1",
        "test_mAP@0.3", "test_mAP@0.5", "test_mAP@0.7", "test_mAP_mean",
        "total_training_time_sec",
    ),
    leaderboard_cols=(
        ("Params", "params"), ("MACs", "macs"), ("mIoU", "test_mIoU"),
        ("Dice", "test_dice_mean"), ("Pixel Acc", "test_pixel_acc"),
        ("Boundary F1", "test_boundary_f1"), ("mAP@0.5", "test_mAP@0.5"),
        ("Latency (ms)", "latency_median_ms"), ("Size (MB)", "size_mb"),
    ),
    header_label="Models",
    sorted_by_text="Sorted by test mIoU (mean across seeds).",
    group_label="model",
)


def aggregate_decim_results(output_dir: str) -> None:
    """Write decimation-sweep summaries grouped by backbone and decimation."""
    import pandas as pd

    out = pathlib.Path(output_dir)
    runs_dir = out / "runs"
    if not runs_dir.exists():
        print(f"No runs directory at {runs_dir}, nothing to aggregate.")
        return

    records = _load_records(runs_dir)
    if not records:
        print("No JSON result files found.")
        return

    df = pd.DataFrame(records)
    if "decim_factor" not in df.columns:
        df["decim_factor"] = 1
    if "input_length" not in df.columns:
        df["input_length"] = None

    per_run_cols = [
        "backbone", "head", "dataset", "decim_factor", "input_length", "seed",
        "decim_segment_length", "params", "macs", "size_mb",
        "latency_median_ms", "peak_ram_mb", "best_val_accuracy", "best_epoch",
        "test_mAP@0.3", "test_mAP@0.5", "test_mAP@0.7", "test_mAP_mean",
        "total_training_time_sec",
    ]
    per_run_cols = [c for c in per_run_cols if c in df.columns]
    per_run_df = df[per_run_cols].sort_values(
        ["backbone", "decim_factor", "seed"]
    )
    per_run_csv = out / "summary.csv"
    per_run_df.to_csv(per_run_csv, index=False)
    print(f"\nPer-run summary written to {per_run_csv}")
    print(per_run_df.to_string(index=False))

    numeric_cols = [
        "params", "macs", "size_mb", "latency_median_ms", "peak_ram_mb",
        "best_val_accuracy", "test_mAP@0.3", "test_mAP@0.5",
        "test_mAP@0.7", "test_mAP_mean", "total_training_time_sec",
    ]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    rows = []
    for (backbone, decim), grp in df.groupby(["backbone", "decim_factor"]):
        row = {
            "backbone": backbone,
            "dataset": grp["dataset"].iloc[0] if "dataset" in grp else None,
            "decim_factor": int(decim),
            "input_length": (
                int(grp["input_length"].iloc[0])
                if grp["input_length"].notna().any()
                else None
            ),
            "decim_segment_length": (
                int(grp["decim_segment_length"].iloc[0])
                if "decim_segment_length" in grp
                and grp["decim_segment_length"].notna().any()
                else None
            ),
            "num_seeds": len(grp),
        }
        for c in numeric_cols:
            row[f"{c}_mean"] = round(float(grp[c].mean()), 4)
            if len(grp) > 1:
                row[f"{c}_std"] = round(float(grp[c].std()), 4)
        rows.append(row)

    agg_df = pd.DataFrame(rows).sort_values(
        ["backbone", "decim_factor"], ascending=[True, True]
    )
    agg_csv = out / "summary_by_backbone_decim.csv"
    agg_df.to_csv(agg_csv, index=False)
    print(f"\nAggregated summary written to {agg_csv}")

    has_test_metrics = "test_mAP@0.5_mean" in agg_df.columns
    rank_metric = "test_mAP@0.5_mean" if has_test_metrics else "best_val_accuracy_mean"
    ranked = agg_df.sort_values(rank_metric, ascending=False)
    leaderboard_path = out / "leaderboard.md"
    with leaderboard_path.open("w") as f:
        f.write("# Decim-Sweep Detection Leaderboard\n\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write(f"Runs: {len(df)} | Backbones: {df['backbone'].nunique()} | ")
        f.write(f"Decim factors: {sorted(df['decim_factor'].unique().tolist())}\n\n")
        if has_test_metrics:
            f.write("Sorted by test mAP@0.5 (mean across seeds).\n\n")
        else:
            f.write(
                "Validation-only runs: held-out test evaluation was deferred. "
                "Sorted by best validation mAP@0.5 (mean across seeds).\n\n"
            )
        f.write(
            "| Rank | Backbone | D | Input L | mAP@0.5 | mAP@0.3 | "
            "mAP@0.7 | Latency (ms) | Size (MB) |\n"
        )
        f.write(
            "|------|----------|---|---------|---------|---------|---------|"
            "--------------|-----------|\n"
        )
        for rank, (_, row) in enumerate(ranked.iterrows(), 1):
            input_length = row.get("input_length")
            length_str = (
                f"{int(input_length):,}"
                if input_length is not None and input_length == input_length
                else "N/A"
            )
            f.write(
                f"| {rank} | {row['backbone']} | {int(row['decim_factor'])} | "
                f"{length_str} | {_fmt_metric(row, 'test_mAP@0.5') if has_test_metrics else 'deferred'} | "
                f"{_fmt_metric(row, 'test_mAP@0.3')} | "
                f"{_fmt_metric(row, 'test_mAP@0.7')} | "
                f"{_fmt_metric(row, 'latency_median_ms')} | "
                f"{_fmt_metric(row, 'size_mb')} |\n"
            )
    print(f"Leaderboard written to {leaderboard_path}")
