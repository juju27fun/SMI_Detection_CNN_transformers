"""Cross-task leaderboard aggregator for Phase 4.

Joins four artifact streams into a single ranked table spanning all
detection backbones and segmentation segmenters:

    * Detection training JSONs    in <detection-dir>/runs/*.json
    * Segmentation training JSONs in <segmentation-dir>/runs/*.json
    * Detection OOD JSONs         in <detection-dir>/*_best_ood.json
    * Segmentation OOD JSONs      in <segmentation-dir>/*_best_ood.json

Detection training JSONs name the model field `backbone`; segmentation
training JSONs name it `model`. This aggregator normalises both streams
to a unified `model` column so the resulting dataframe spans both tasks.

The cross-task ranking key is `test_mAP@0.5`, which detection emits
natively and segmentation produces via `mask_to_intervals` +
`compute_map1d` (see `detseg/train_segmentation.py`). In addition, each
row retains the task-native score (`test_mAP@0.5` for detection,
`test_mIoU` for segmentation) under `primary_metric_value`.

Outputs (into `--output-dir`, default `artifacts/SMI_Detection_CNN_transformers/combined/detseg_output_combined`):

    1. summary.csv            — one row per (task, model, seed)
    2. summary_by_model.csv   — aggregated mean/std across seeds
    3. leaderboard.md         — single ranked markdown table

Usage
-----
    python -m detseg.aggregate_leaderboard
    python -m detseg.aggregate_leaderboard \
        --detection-dir artifacts/SMI_Detection_CNN_transformers/detection/detseg_output \
        --segmentation-dir artifacts/SMI_Detection_CNN_transformers/segmentation/detseg_output_seg \
        --output-dir artifacts/SMI_Detection_CNN_transformers/combined/detseg_output_combined
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from datetime import datetime

# Filename pattern for OOD json: {model}-{task}-seed{seed}-{run}_best_ood.json
_OOD_RE = re.compile(
    r"^(?P<model>[a-z0-9_]+?)-(?P<task>detection|segmentation)"
    r"-seed(?P<seed>\d+)-(?P<run>[A-Za-z0-9_]+)_best_ood$"
)

# Efficiency/profile columns shared by both task schemas.
_EFFICIENCY_COLS = (
    "params", "macs", "size_mb", "latency_median_ms", "peak_ram_mb",
)

# OOD columns carried over from the sibling *_ood.json.
_OOD_COLS = (
    "noise_ood/auroc_msp",
    "noise_ood/auroc_energy",
    "noise_ood/fpr95_msp",
    "noise_ood/fpr95_energy",
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cross-task leaderboard aggregator (Phase 4)."
    )
    p.add_argument("--detection-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/detection/detseg_output")
    p.add_argument("--segmentation-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/segmentation/detseg_output_seg")
    p.add_argument("--output-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/combined/detseg_output_combined")
    return p


# ───────────────────────────────────────────────────────────────────
# Loaders
# ───────────────────────────────────────────────────────────────────
def _load_training_records(
    runs_dir: pathlib.Path, task: str
) -> list[dict]:
    """Load every training JSON in <runs_dir>/ and normalise to a common schema.

    Detection JSONs use `backbone`, segmentation JSONs use `model`. This
    rewrites both to `model` so a single dataframe spans both tasks.
    """
    if not runs_dir.exists():
        return []
    records = []
    for jf in sorted(runs_dir.glob("*.json")):
        with open(jf) as f:
            rec = json.load(f)
        # Normalise backbone → model.
        if "model" not in rec and "backbone" in rec:
            rec["model"] = rec["backbone"]
        rec["task"] = task
        records.append(rec)
    return records


def _load_ood_records(
    ckpt_dir: pathlib.Path, expected_task: str
) -> dict[tuple[str, str, int], dict]:
    """Load every *_best_ood.json and key by (task, model, seed).

    `expected_task` is only used as a sanity check against the inferred
    task in the filename.
    """
    if not ckpt_dir.exists():
        return {}
    ood: dict[tuple[str, str, int], dict] = {}
    for jf in sorted(ckpt_dir.glob("*_best_ood.json")):
        m = _OOD_RE.match(jf.stem)
        if m is None:
            print(f"  [warn] OOD JSON with unparseable name: {jf.name}")
            continue
        task = m.group("task")
        if task != expected_task:
            print(
                f"  [warn] OOD JSON {jf.name} has task={task!r} but lives in "
                f"{ckpt_dir} (expected {expected_task!r}); using filename task."
            )
        with open(jf) as f:
            payload = json.load(f)
        key = (task, m.group("model"), int(m.group("seed")))
        ood[key] = payload
    return ood


# ───────────────────────────────────────────────────────────────────
# Aggregation
# ───────────────────────────────────────────────────────────────────
def aggregate(
    detection_dir: str,
    segmentation_dir: str,
    output_dir: str,
) -> int:
    import pandas as pd  # local import to keep --help snappy

    det_dir = pathlib.Path(detection_dir)
    seg_dir = pathlib.Path(segmentation_dir)
    out_dir = pathlib.Path(output_dir)

    det_records = _load_training_records(det_dir / "runs", task="detection")
    seg_records = _load_training_records(seg_dir / "runs", task="segmentation")
    det_ood = _load_ood_records(det_dir, expected_task="detection")
    seg_ood = _load_ood_records(seg_dir, expected_task="segmentation")

    print(
        f"Loaded: detection runs={len(det_records)}  ood={len(det_ood)}  | "
        f"segmentation runs={len(seg_records)}  ood={len(seg_ood)}"
    )

    all_records = det_records + seg_records
    if not all_records:
        print("No training JSONs found under either directory; nothing to aggregate.")
        return 1

    # Build per-run rows.
    per_run_rows = []
    for rec in all_records:
        task = rec["task"]
        model = rec["model"]
        seed = int(rec["seed"])

        # Native task score (what the per-task leaderboard sorted by).
        if task == "detection":
            primary_name = "test_mAP@0.5"
            primary_value = rec.get("test_mAP@0.5")
        else:
            primary_name = "test_mIoU"
            primary_value = rec.get("test_mIoU")

        row = {
            "task": task,
            "model": model,
            "seed": seed,
            "primary_metric_name": primary_name,
            "primary_metric_value": primary_value,
            # Cross-task common axis. Both schemas expose this.
            "test_mAP@0.5": rec.get("test_mAP@0.5"),
            # Keep mIoU around so we can show "mIoU/native" in markdown
            # even for rows where the primary metric is already mAP@0.5.
            "test_mIoU": rec.get("test_mIoU"),
            "total_training_time_sec": rec.get("total_training_time_sec"),
            "param_budget": rec.get("param_budget"),
            "budget_params_actual": rec.get("budget_params_actual"),
        }
        for c in _EFFICIENCY_COLS:
            row[c] = rec.get(c)

        # Join in OOD metrics.
        ood_src = det_ood if task == "detection" else seg_ood
        ood_payload = ood_src.get((task, model, seed))
        for c in _OOD_COLS:
            row[c] = ood_payload.get(c) if ood_payload is not None else None

        per_run_rows.append(row)

    df = pd.DataFrame(per_run_rows)
    df = df.sort_values(["task", "model", "seed"]).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)

    # ── summary.csv ──
    per_run_cols = [
        "task", "model", "seed",
        "params", "macs", "size_mb", "latency_median_ms", "peak_ram_mb",
        "param_budget", "budget_params_actual",
        "primary_metric_name", "primary_metric_value",
        "test_mAP@0.5",
        *_OOD_COLS,
        "total_training_time_sec",
    ]
    per_run_cols = [c for c in per_run_cols if c in df.columns]
    summary_csv = out_dir / "summary.csv"
    df[per_run_cols].to_csv(summary_csv, index=False)
    print(f"\nPer-run summary written to {summary_csv}  ({len(df)} rows)")

    # ── summary_by_model.csv ──
    numeric_cols = [
        *_EFFICIENCY_COLS,
        "param_budget",
        "budget_params_actual",
        "test_mAP@0.5",
        "test_mIoU",
        "primary_metric_value",
        *_OOD_COLS,
        "total_training_time_sec",
    ]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    agg_rows = []
    for (task, model), grp in df.groupby(["task", "model"]):
        row = {"task": task, "model": model, "num_seeds": len(grp)}
        # Primary metric name is the same for every row in a single-task
        # group, so we can just take the first.
        row["primary_metric_name"] = grp["primary_metric_name"].iloc[0]
        for c in numeric_cols:
            vals = grp[c].dropna()
            if len(vals) == 0:
                row[f"{c}_mean"] = None
            else:
                row[f"{c}_mean"] = round(float(vals.mean()), 4)
            if len(vals) > 1:
                row[f"{c}_std"] = round(float(vals.std()), 4)
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    # Rank by test_mAP@0.5_mean descending (cross-task axis).
    agg_df = agg_df.sort_values(
        "test_mAP@0.5_mean", ascending=False, na_position="last"
    ).reset_index(drop=True)

    by_model_csv = out_dir / "summary_by_model.csv"
    agg_df.to_csv(by_model_csv, index=False)
    print(f"Aggregated summary written to {by_model_csv}  ({len(agg_df)} rows)")

    # ── leaderboard.md ──
    header_stats = {
        "total_runs": len(df),
        "num_detection": int((df["task"] == "detection").sum()),
        "num_segmentation": int((df["task"] == "segmentation").sum()),
        "num_models": int(df[["task", "model"]].drop_duplicates().shape[0]),
        "max_seeds": int(df.groupby(["task", "model"]).size().max()),
    }
    leaderboard_path = out_dir / "leaderboard.md"
    _write_markdown_leaderboard(agg_df, header_stats, leaderboard_path)
    print(f"Leaderboard written to {leaderboard_path}")

    return 0


# ───────────────────────────────────────────────────────────────────
# Markdown rendering
# ───────────────────────────────────────────────────────────────────
def _is_missing(x) -> bool:
    """True if `x` is None or a NaN float (works with pandas NaN too)."""
    return x is None or (isinstance(x, float) and math.isnan(x))


def _fmt_value(mean, std, places: int = 4) -> str:
    """Render a `mean ± std` cell, or `–` for missing data."""
    if _is_missing(mean):
        return "–"
    if not _is_missing(std):
        return f"{mean:.{places}f} ± {std:.{places}f}"
    return f"{mean:.{places}f}"


def _fmt_int(x) -> str:
    if _is_missing(x):
        return "–"
    return f"{int(x):,}"


def _write_markdown_leaderboard(agg_df, header_stats: dict, path: pathlib.Path) -> None:
    # utf-8 is required: the leaderboard contains `–` (em dash) and `±`.
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Cross-Task Benchmark Leaderboard\n\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write(
            f"Runs: {header_stats['total_runs']}  "
            f"(detection={header_stats['num_detection']}, "
            f"segmentation={header_stats['num_segmentation']})  |  "
            f"Models: {header_stats['num_models']}  |  "
            f"Max seeds per model: {header_stats['max_seeds']}\n\n"
        )
        f.write(
            "Sorted by **test_mAP@0.5** (cross-task common axis; "
            "segmentation masks are converted to intervals via "
            "`mask_to_intervals` + `compute_map1d`).\n\n"
        )
        f.write(
            "| Rank | Task | Model | Params | MACs | Latency (ms) | Size (MB) "
            "| mAP@0.5 (cross-task) | mIoU/native "
            "| OOD AUROC (MSP) | OOD AUROC (Energy) "
            "| OOD FPR@95 (MSP) | OOD FPR@95 (Energy) |\n"
        )
        f.write(
            "|------|------|-------|--------|------|--------------|-----------"
            "|----------------------|-------------"
            "|-----------------|--------------------"
            "|------------------|---------------------|\n"
        )

        for rank, (_, r) in enumerate(agg_df.iterrows(), 1):
            params = _fmt_int(r.get("params_mean"))
            macs = _fmt_int(r.get("macs_mean"))
            latency = _fmt_value(r.get("latency_median_ms_mean"),
                                 r.get("latency_median_ms_std"),
                                 places=3)
            size_mb = _fmt_value(r.get("size_mb_mean"),
                                 r.get("size_mb_std"),
                                 places=3)
            map50 = _fmt_value(r.get("test_mAP@0.5_mean"),
                               r.get("test_mAP@0.5_std"))

            # Native metric column: mIoU for segmentation rows,
            # em dash for detection rows (native == cross-task axis).
            if r["task"] == "segmentation":
                native = _fmt_value(r.get("test_mIoU_mean"),
                                    r.get("test_mIoU_std"))
            else:
                native = "–"

            auroc_msp = _fmt_value(r.get("noise_ood/auroc_msp_mean"),
                                   r.get("noise_ood/auroc_msp_std"))
            auroc_energy = _fmt_value(r.get("noise_ood/auroc_energy_mean"),
                                      r.get("noise_ood/auroc_energy_std"))
            fpr95_msp = _fmt_value(r.get("noise_ood/fpr95_msp_mean"),
                                   r.get("noise_ood/fpr95_msp_std"))
            fpr95_energy = _fmt_value(r.get("noise_ood/fpr95_energy_mean"),
                                      r.get("noise_ood/fpr95_energy_std"))

            f.write(
                f"| {rank} | {r['task']} | {r['model']} | {params} | {macs} | "
                f"{latency} | {size_mb} | {map50} | {native} | "
                f"{auroc_msp} | {auroc_energy} | "
                f"{fpr95_msp} | {fpr95_energy} |\n"
            )
        f.write("\n")


def main() -> int:
    args = _build_parser().parse_args()
    return aggregate(
        detection_dir=args.detection_dir,
        segmentation_dir=args.segmentation_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
