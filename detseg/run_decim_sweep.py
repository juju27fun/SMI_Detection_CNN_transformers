"""Orchestrate the decimation-sweep training axis on the long-sequence dataset.

Spawns one ``python -m detseg.train_detection`` subprocess per
``(backbone, decim_factor, seed)``. Mirrors the pattern of
``run_all_detection.py`` but adds a 4th sweep axis (decim_factor) and
forwards ``--decim-factor`` / ``--native-length`` / ``--data-dir`` to the
trainer. Tier semantics: tier=1 fixed (standard / clean) — no robustness
matrix in this sweep.

Dataset status note: after the 2026-05-07 Wave 5 integrity audit, historical
long-sequence D>1 runs without ``decim_segment_length`` in their JSON metadata
must be treated as legacy/global FFT decimation. New D>1 long-sequence runs
should use ``datasets/processed/yolo-long-wave4/v1`` and record
``decim_segment_length=16384``
or another audited source-segment length.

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
import pathlib
import subprocess
import sys

from detseg.benchmark_tables import aggregate_decim_results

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
    p.add_argument("--class-weights", choices=["none", "balanced"], default="none",
                   help="Positive-cell class weighting forwarded to train_detection.")
    p.add_argument("--native-length", type=int, default=65536,
                   help="Pre-decimation signal length. Default 65536 = nseq=4 x 16384.")
    p.add_argument("--decim-segment-length", type=int, default=None,
                   help="Optional source segment length forwarded to train_detection "
                        "for chunk-wise decimation. Omit to infer from dataset.yaml.")
    p.add_argument("--data-dir", type=str, default="datasets/processed/yolo-long-wave4/v1",
                   help="Long-sequence dataset root. Default is the Wave 4 "
                        "validated dataset; pass data/yolo/legacy/yolo_dataset_long "
                        "only for explicit legacy comparisons.")
    p.add_argument("--data-audit", choices=["off", "warn", "strict"], default=None,
                   help="Forward --data-audit to train_detection. Omit to use "
                        "the trainer default warning preflight.")
    p.add_argument("--data-audit-max-long-samples", type=int, default=None,
                   help="Forward --data-audit-max-long-samples to train_detection.")
    p.add_argument("--output-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/decimation/detseg_output_decim_long")
    p.add_argument("--amp", action="store_true",
                   help="Forward --amp to every launched run.")
    p.add_argument("--grad-clip-norm", type=float, default=None,
                   help="Forward --grad-clip-norm to every launched run.")
    p.add_argument("--lr-warmup-epochs", type=int, default=None,
                   help="Forward --lr-warmup-epochs to every launched run "
                        "(recommended ≥3 for swin1d / patchtst).")
    p.add_argument("--num-workers", type=int, default=None,
                   help="Forward --num-workers to every launched run.")
    p.add_argument("--latency-warmup", type=int, default=None,
                   help="Forward CPU latency warmup iterations to every run.")
    p.add_argument("--latency-runs", type=int, default=None,
                   help="Forward CPU latency measurement iterations to every run.")
    p.add_argument("--defer-test", action="store_true",
                   help="Forward --defer-test so checkpoints are selected on validation "
                        "without evaluating the held-out test split.")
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
        "--class-weights", args.class_weights,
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
    if args.latency_warmup is not None:
        cmd.extend(["--latency-warmup", str(args.latency_warmup)])
    if args.latency_runs is not None:
        cmd.extend(["--latency-runs", str(args.latency_runs)])
    if args.defer_test:
        cmd.append("--defer-test")
    if args.decim_segment_length is not None:
        cmd.extend(["--decim-segment-length", str(args.decim_segment_length)])
    if args.data_audit is not None:
        cmd.extend(["--data-audit", args.data_audit])
    if args.data_audit_max_long_samples is not None:
        cmd.extend(["--data-audit-max-long-samples", str(args.data_audit_max_long_samples)])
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
    aggregate_decim_results(output_dir)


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
    print(f"  Class wts: {args.class_weights}")
    print(f"  Data:      {args.data_dir}")
    print(f"  Output:    {args.output_dir}")
    if any(d > 1 for d in decims):
        decim_mode = (
            f"explicit chunk_length={args.decim_segment_length}"
            if args.decim_segment_length is not None
            else "infer chunk_length from dataset.yaml signal_lengths.source_segment"
        )
        print(f"  D>1 mode:  {decim_mode}")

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
