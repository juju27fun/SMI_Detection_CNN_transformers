"""Orchestrate the segmentation benchmark: 4 models × N seeds.

Spawns one `python -m detseg.train_segmentation` subprocess per (model,
seed). After all runs finish (or `--aggregate-only` is set), loads all
JSON results in `output_dir/runs/` and writes:
  - `output_dir/summary.csv`  — one row per (model, seed)
  - `output_dir/summary_by_model.csv`  — aggregated mean/std across seeds
  - `output_dir/leaderboard.md`        — ranked table sorted by test mIoU

Usage:
    # Full run (4 models × 3 seeds, online W&B)
    python -m detseg.run_all_segmentation --epochs 50

    # Offline W&B
    python -m detseg.run_all_segmentation --epochs 50 --wandb-offline

    # Subset of models
    python -m detseg.run_all_segmentation --models phasenet,ecg_delnet --seeds 42,123

    # Re-aggregate without re-training
    python -m detseg.run_all_segmentation --aggregate-only
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from datetime import datetime

DEFAULT_MODELS = ("phasenet", "ecg_delnet", "ed_tcn", "ms_tcn")
DEFAULT_SEEDS = (42, 123, 7)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Segmentation benchmark orchestrator.")
    p.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS),
                   help="Comma-separated list of segmenter names.")
    p.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS),
                   help="Comma-separated list of seeds.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--data-dir", type=str, default="yolo_dataset")
    p.add_argument("--output-dir", type=str, default="detseg_output_seg")
    p.add_argument("--wandb-offline", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--aggregate-only", action="store_true",
                   help="Skip training; just load existing JSONs and re-aggregate.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip runs whose JSON result already exists.")
    p.add_argument("--postprocess", dest="postprocess",
                   action=argparse.BooleanOptionalAction, default=True,
                   help="After each training run, run detseg.postprocess to add "
                        "latency scaling + quantisation metrics to the JSON. "
                        "Pass --no-postprocess to disable. Default: enabled.")
    p.add_argument("--postprocess-with-deltaap", action="store_true",
                   help="Also compute FP32 vs INT8 DeltaAP during postprocess. Slow.")
    p.add_argument("--postprocess-scaling-device", choices=["cpu", "cuda"],
                   default="cpu",
                   help="Device used by postprocess for the input-length sweep.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands without executing them.")
    return p


def _run_one(model: str, seed: int, args) -> int:
    cmd = [
        sys.executable, "-m", "detseg.train_segmentation",
        "--model", model,
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--data-dir", args.data_dir,
        "--output-dir", args.output_dir,
        "--run-id", f"run{seed}",
    ]
    if args.wandb_offline:
        cmd.append("--wandb-offline")
    if args.no_wandb:
        cmd.append("--no-wandb")

    print(f"\n{'=' * 70}")
    print(f"  Running: model={model}  seed={seed}")
    print(f"  Cmd: {' '.join(cmd)}")
    print(f"{'=' * 70}")
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


def _postprocess_one(model: str, seed: int, args) -> int:
    """Run detseg.postprocess on a single finished JSON."""
    run_tag = f"{model}-segmentation-seed{seed}-run{seed}"
    json_path = pathlib.Path(args.output_dir) / "runs" / f"{run_tag}.json"
    if not json_path.exists():
        print(f"  [postprocess] missing {json_path.name}; skipping")
        return 0
    cmd = [
        sys.executable, "-m", "detseg.postprocess",
        "--runs-dir", str(json_path.parent),
        "--output-dir", args.output_dir,
        "--data-dir", args.data_dir,
        "--scaling-device", args.postprocess_scaling_device,
        "--pattern", json_path.name,
    ]
    if args.postprocess_with_deltaap:
        cmd.append("--with-deltaap")
    print(f"\n  Postprocessing: {run_tag}")
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


def aggregate_results(output_dir: str) -> None:
    """Load all JSONs in <output_dir>/runs/ and write summary.csv + leaderboard.md."""
    import pandas as pd  # local import to avoid pandas cost on dry-run

    out = pathlib.Path(output_dir)
    runs_dir = out / "runs"
    if not runs_dir.exists():
        print(f"No runs directory at {runs_dir}, nothing to aggregate.")
        return

    records = []
    for jf in sorted(runs_dir.glob("*.json")):
        with open(jf) as f:
            records.append(json.load(f))
    if not records:
        print("No JSON result files found.")
        return

    df = pd.DataFrame(records)

    # Per-run table.
    per_run_cols = [
        "model", "seed", "params", "macs", "size_mb",
        "latency_median_ms", "peak_ram_mb",
        "best_val_accuracy", "best_epoch",
        "test_mIoU", "test_dice_mean", "test_pixel_acc", "test_boundary_f1",
        "test_mAP@0.5",
        "total_training_time_sec",
    ]
    per_run_cols = [c for c in per_run_cols if c in df.columns]
    per_run_df = df[per_run_cols].sort_values(["model", "seed"])
    per_run_csv = out / "summary.csv"
    per_run_df.to_csv(per_run_csv, index=False)
    print(f"\nPer-run summary written to {per_run_csv}")
    print(per_run_df.to_string(index=False))

    # Aggregated by model.
    numeric_cols = [
        "params", "macs", "size_mb", "latency_median_ms", "peak_ram_mb",
        "best_val_accuracy",
        "test_mIoU", "test_dice_mean", "test_pixel_acc", "test_boundary_f1",
        "test_mAP@0.3", "test_mAP@0.5", "test_mAP@0.7", "test_mAP_mean",
        "total_training_time_sec",
    ]
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    rows = []
    for model, grp in df.groupby("model"):
        row = {"model": model, "num_seeds": len(grp)}
        for c in numeric_cols:
            row[f"{c}_mean"] = round(float(grp[c].mean()), 4)
            if len(grp) > 1:
                row[f"{c}_std"] = round(float(grp[c].std()), 4)
        rows.append(row)
    agg_df = pd.DataFrame(rows).sort_values("test_mIoU_mean", ascending=False)
    agg_csv = out / "summary_by_model.csv"
    agg_df.to_csv(agg_csv, index=False)
    print(f"\nAggregated summary written to {agg_csv}")

    # Markdown leaderboard.
    leaderboard_path = out / "leaderboard.md"
    with open(leaderboard_path, "w") as f:
        f.write("# Segmentation Benchmark Leaderboard\n\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write(f"Runs: {len(df)} | Models: {df['model'].nunique()} | ")
        f.write(f"Seeds per model: {df.groupby('model').size().max()}\n\n")
        f.write("Sorted by test mIoU (mean across seeds).\n\n")
        f.write("| Rank | Model | Params | MACs | mIoU | Dice | Pixel Acc | Boundary F1 | mAP@0.5 | Latency (ms) | Size (MB) |\n")
        f.write("|------|-------|--------|------|------|------|-----------|-------------|---------|--------------|-----------|\n")
        for rank, (_, r) in enumerate(agg_df.iterrows(), 1):
            params = int(r["params_mean"]) if "params_mean" in r else 0
            macs = int(r["macs_mean"]) if "macs_mean" in r and r["macs_mean"] == r["macs_mean"] else None
            macs_str = f"{macs:,}" if macs else "N/A"

            def fmt(key):
                mean = r.get(f"{key}_mean")
                std = r.get(f"{key}_std")
                if mean is None or mean != mean:
                    return "N/A"
                if std is not None and std == std:
                    return f"{mean:.3f} ± {std:.3f}"
                return f"{mean:.3f}"

            f.write(
                f"| {rank} | {r['model']} | {params:,} | {macs_str} | "
                f"{fmt('test_mIoU')} | {fmt('test_dice_mean')} | "
                f"{fmt('test_pixel_acc')} | {fmt('test_boundary_f1')} | "
                f"{fmt('test_mAP@0.5')} | "
                f"{fmt('latency_median_ms')} | {fmt('size_mb')} |\n"
            )
        f.write("\n")
    print(f"Leaderboard written to {leaderboard_path}")


def main() -> int:
    args = _build_parser().parse_args()

    if args.aggregate_only:
        aggregate_results(args.output_dir)
        return 0

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    runs_dir = pathlib.Path(args.output_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Plan: {len(models)} models × {len(seeds)} seeds = {len(models) * len(seeds)} runs")
    print(f"  Models: {models}")
    print(f"  Seeds:  {seeds}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Output: {args.output_dir}")

    n_ok, n_fail, n_skip = 0, 0, 0
    for model in models:
        for seed in seeds:
            run_tag = f"{model}-segmentation-seed{seed}-run{seed}"
            expected_json = runs_dir / f"{run_tag}.json"
            if args.skip_existing and expected_json.exists():
                print(f"  [SKIP] {run_tag} (result exists)")
                n_skip += 1
                if args.postprocess:
                    _postprocess_one(model, seed, args)
                continue
            rc = _run_one(model, seed, args)
            if rc == 0:
                n_ok += 1
                if args.postprocess:
                    _postprocess_one(model, seed, args)
            else:
                n_fail += 1
                print(f"  [FAIL] {run_tag} (rc={rc})")

    print(f"\n{'=' * 70}")
    print(f"Done. ok={n_ok}  fail={n_fail}  skip={n_skip}")
    print(f"{'=' * 70}")

    if not args.dry_run:
        aggregate_results(args.output_dir)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
