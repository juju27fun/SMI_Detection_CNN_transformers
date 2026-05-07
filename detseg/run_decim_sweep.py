"""Orchestrate the decimation-sweep training axis on the long-sequence dataset.

Spawns one ``python -m detseg.train_detection`` subprocess per
``(backbone, decim_factor, seed)``. Mirrors the pattern of
``run_all_detection.py`` but adds a 4th sweep axis (decim_factor) and
forwards ``--decim-factor`` / ``--native-length`` / ``--data-dir`` to the
trainer. Tier semantics: tier=1 fixed (standard / clean) — no robustness
matrix in this sweep.

After all runs finish (or ``--aggregate-only`` is set), loads every JSON
in ``<output_dir>/runs/`` and writes:
  - ``summary.csv``                       — one row per (backbone, decim, seed)
  - ``summary_by_backbone_decim.csv``     — aggregated mean/std across seeds
  - ``leaderboard.md``                    — ranked by test mAP@0.5

Usage
-----
::

    # Full first-pass sweep (7 backbones x 5 decims x 1 seed = 35 runs)
    python -m detseg.run_decim_sweep --epochs 50 --wandb-offline

    # Subset
    python -m detseg.run_decim_sweep --backbones fcn1d,resnet1d \
        --decims 1,4,16 --seeds 42,123

    # Re-aggregate without re-training
    python -m detseg.run_decim_sweep --aggregate-only

    # Plot accuracy_vs_length.pdf via the existing helper
    python -c "from detseg.plotting import generate_accuracy_vs_length; ..."
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from datetime import datetime

DEFAULT_BACKBONES = (
    "fcn1d", "resnet1d", "inception1d", "tcn1d", "conv1d_gap",
    "swin1d", "convnext1d",
)
DEFAULT_DECIMS = (1, 2, 4, 8, 16)
DEFAULT_SEEDS = (42,)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Decimation-sweep orchestrator for the long-sequence "
                    "detection benchmark.")
    p.add_argument("--backbones", type=str, default=",".join(DEFAULT_BACKBONES),
                   help="Comma-separated list of backbones.")
    p.add_argument("--head", type=str, default="yolo",
                   choices=["yolo", "fcos", "detr"],
                   help="Detection head used for every run (default: yolo).")
    p.add_argument("--decims", type=str,
                   default=",".join(str(d) for d in DEFAULT_DECIMS),
                   help="Comma-separated decimation factors. Each must divide "
                        "--native-length exactly.")
    p.add_argument("--seeds", type=str,
                   default=",".join(str(s) for s in DEFAULT_SEEDS),
                   help="Comma-separated random seeds.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--native-length", type=int, default=65536,
                   help="Pre-decimation signal length. Default 65536 = nseq=4 x 16384.")
    p.add_argument("--decim-segment-length", type=int, default=None,
                   help="Optional source segment length forwarded to train_detection "
                        "for chunk-wise decimation. Omit to infer from dataset.yaml.")
    p.add_argument("--data-dir", type=str, default="yolo_dataset_long")
    p.add_argument("--output-dir", type=str, default="detseg_output_decim_long")
    p.add_argument("--amp", action="store_true",
                   help="Forward --amp to every launched run.")
    p.add_argument("--grad-clip-norm", type=float, default=None,
                   help="Forward --grad-clip-norm to every launched run.")
    p.add_argument("--lr-warmup-epochs", type=int, default=None,
                   help="Forward --lr-warmup-epochs to every launched run "
                        "(recommended ≥3 for swin1d / patchtst).")
    p.add_argument("--num-workers", type=int, default=None,
                   help="Forward --num-workers to every launched run.")
    p.add_argument("--wandb-offline", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--aggregate-only", action="store_true",
                   help="Skip training; just load existing JSONs and re-aggregate.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip runs whose JSON result already exists.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands without executing them.")
    return p


def _run_tag(backbone: str, head: str, decim: int, seed: int) -> str:
    if decim > 1:
        return f"{backbone}-{head}-D{decim}-seed{seed}-run{seed}"
    return f"{backbone}-{head}-seed{seed}-run{seed}"


def _run_one(backbone: str, head: str, decim: int, seed: int, args) -> int:
    cmd = [
        sys.executable, "-m", "detseg.train_detection",
        "--backbone", backbone,
        "--head", head,
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--data-dir", args.data_dir,
        "--output-dir", args.output_dir,
        "--decim-factor", str(decim),
        "--native-length", str(args.native_length),
        "--run-id", f"run{seed}",
    ]
    if args.amp:
        cmd.append("--amp")
    if args.grad_clip_norm is not None:
        cmd.extend(["--grad-clip-norm", str(args.grad_clip_norm)])
    if args.lr_warmup_epochs is not None:
        cmd.extend(["--lr-warmup-epochs", str(args.lr_warmup_epochs)])
    if args.num_workers is not None:
        cmd.extend(["--num-workers", str(args.num_workers)])
    if args.decim_segment_length is not None:
        cmd.extend(["--decim-segment-length", str(args.decim_segment_length)])
    if args.wandb_offline:
        cmd.append("--wandb-offline")
    if args.no_wandb:
        cmd.append("--no-wandb")

    print(f"\n{'=' * 70}")
    print(f"  Running: backbone={backbone}  head={head}  D={decim}  seed={seed}")
    print(f"  Cmd: {' '.join(cmd)}")
    print(f"{'=' * 70}")
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


def aggregate_results(output_dir: str) -> None:
    """Load every JSON under <output_dir>/runs/ and emit summary + leaderboard.

    The grouping key for the aggregated summary is (backbone, decim_factor)
    so each row of summary_by_backbone_decim.csv is one (model, length)
    point on the accuracy_vs_length curve.
    """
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
    if "decim_factor" not in df.columns:
        # Legacy run without the field — assume D=1.
        df["decim_factor"] = 1
    if "input_length" not in df.columns:
        df["input_length"] = None

    per_run_cols = [
        "backbone", "head", "decim_factor", "input_length", "seed",
        "params", "macs", "size_mb",
        "latency_median_ms", "peak_ram_mb",
        "best_val_accuracy", "best_epoch",
        "test_mAP@0.3", "test_mAP@0.5", "test_mAP@0.7", "test_mAP_mean",
        "total_training_time_sec",
    ]
    per_run_cols = [c for c in per_run_cols if c in df.columns]
    per_run_df = df[per_run_cols].sort_values(
        ["backbone", "decim_factor", "seed"])
    per_run_csv = out / "summary.csv"
    per_run_df.to_csv(per_run_csv, index=False)
    print(f"\nPer-run summary written to {per_run_csv}")
    print(per_run_df.to_string(index=False))

    numeric_cols = [
        "params", "macs", "size_mb", "latency_median_ms", "peak_ram_mb",
        "best_val_accuracy",
        "test_mAP@0.3", "test_mAP@0.5", "test_mAP@0.7", "test_mAP_mean",
        "total_training_time_sec",
    ]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    rows = []
    for (backbone, decim), grp in df.groupby(["backbone", "decim_factor"]):
        row = {
            "backbone": backbone,
            "decim_factor": int(decim),
            "input_length": int(grp["input_length"].iloc[0])
                if grp["input_length"].notna().any() else None,
            "num_seeds": len(grp),
        }
        for c in numeric_cols:
            row[f"{c}_mean"] = round(float(grp[c].mean()), 4)
            if len(grp) > 1:
                row[f"{c}_std"] = round(float(grp[c].std()), 4)
        rows.append(row)
    agg_df = pd.DataFrame(rows).sort_values(
        ["backbone", "decim_factor"], ascending=[True, True])
    agg_csv = out / "summary_by_backbone_decim.csv"
    agg_df.to_csv(agg_csv, index=False)
    print(f"\nAggregated summary written to {agg_csv}")

    # Markdown leaderboard, ranked by best test mAP@0.5 across all (backbone, decim)
    leaderboard_path = out / "leaderboard.md"
    ranked = agg_df.sort_values("test_mAP@0.5_mean", ascending=False)
    with open(leaderboard_path, "w") as f:
        f.write("# Decim-Sweep Detection Leaderboard\n\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write(f"Runs: {len(df)} | Backbones: {df['backbone'].nunique()} | ")
        f.write(f"Decim factors: {sorted(df['decim_factor'].unique().tolist())}\n\n")
        f.write("Sorted by test mAP@0.5 (mean across seeds).\n\n")
        f.write("| Rank | Backbone | D | Input L | mAP@0.5 | mAP@0.3 | mAP@0.7 | "
                "Latency (ms) | Size (MB) |\n")
        f.write("|------|----------|---|---------|---------|---------|---------|"
                "--------------|-----------|\n")

        def _fmt(r, key):
            mean = r.get(f"{key}_mean")
            std = r.get(f"{key}_std")
            if mean is None or mean != mean:
                return "N/A"
            if std is not None and std == std:
                return f"{mean:.3f} ± {std:.3f}"
            return f"{mean:.3f}"

        for rank, (_, r) in enumerate(ranked.iterrows(), 1):
            L = r.get("input_length")
            L_str = f"{int(L):,}" if L is not None and L == L else "N/A"
            f.write(
                f"| {rank} | {r['backbone']} | {int(r['decim_factor'])} | "
                f"{L_str} | {_fmt(r, 'test_mAP@0.5')} | {_fmt(r, 'test_mAP@0.3')} | "
                f"{_fmt(r, 'test_mAP@0.7')} | {_fmt(r, 'latency_median_ms')} | "
                f"{_fmt(r, 'size_mb')} |\n"
            )
        f.write("\n")
    print(f"Leaderboard written to {leaderboard_path}")


def main() -> int:
    args = _build_parser().parse_args()

    if args.aggregate_only:
        aggregate_results(args.output_dir)
        return 0

    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    decims = [int(d) for d in args.decims.split(",") if d.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    # Fail fast on invalid decim factors so we don't burn 30 minutes per backbone
    # before discovering the divisibility error.
    for d in decims:
        if d <= 0:
            raise ValueError(f"decim factor must be > 0 (got {d})")
        if args.native_length % d != 0:
            raise ValueError(
                f"native_length {args.native_length} not divisible by decim "
                f"factor {d}; AdaptiveBandpassDecimate requires integer stride.")

    runs_dir = pathlib.Path(args.output_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    total = len(backbones) * len(decims) * len(seeds)
    print(f"Plan: {len(backbones)} backbones x {len(decims)} decims x "
          f"{len(seeds)} seeds = {total} runs")
    print(f"  Backbones: {backbones}")
    print(f"  Head:      {args.head}")
    print(f"  Decims:    {decims}  -> input lengths {[args.native_length // d for d in decims]}")
    print(f"  Seeds:     {seeds}")
    print(f"  Epochs:    {args.epochs}")
    print(f"  Data:      {args.data_dir}")
    print(f"  Output:    {args.output_dir}")

    n_ok, n_fail, n_skip = 0, 0, 0
    for backbone in backbones:
        for decim in decims:
            for seed in seeds:
                run_tag = _run_tag(backbone, args.head, decim, seed)
                expected_json = runs_dir / f"{run_tag}.json"
                if args.skip_existing and expected_json.exists():
                    print(f"  [SKIP] {run_tag} (result exists)")
                    n_skip += 1
                    continue
                rc = _run_one(backbone, args.head, decim, seed, args)
                if rc == 0:
                    n_ok += 1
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
