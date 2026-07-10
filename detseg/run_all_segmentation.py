"""Orchestrate the segmentation benchmark: model zoo × N seeds.

Spawns one `python -m detseg.train_segmentation` subprocess per (model,
seed). After all runs finish (or `--aggregate-only` is set), loads all
JSON results in `output_dir/runs/` and writes:
  - `output_dir/summary.csv`  — one row per (model, seed)
  - `output_dir/summary_by_model.csv`  — aggregated mean/std across seeds
  - `output_dir/leaderboard.md`        — ranked table sorted by test mIoU

Usage:
    # Full run (default model zoo × 3 seeds, online W&B)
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
import pathlib
import subprocess
import sys

from detseg.benchmark_tables import SEGMENTATION_SPEC, aggregate_results as _aggregate_results

DEFAULT_MODELS = ("phasenet", "ecg_delnet", "ed_tcn", "ms_tcn", "patchtst", "swin1d")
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
    p.add_argument("--lr-cnn", type=float, default=None,
                   help="Forward --lr-cnn to train_segmentation. Omit to use trainer default.")
    p.add_argument("--lr-transformer", type=float, default=None,
                   help="Forward --lr-transformer to train_segmentation. Omit to use trainer default.")
    p.add_argument("--lr-warmup-epochs", type=int, default=None,
                   help="Forward --lr-warmup-epochs to train_segmentation. Omit to use trainer default.")
    p.add_argument("--param-budget", type=int, default=None,
                   help="Forward --param-budget to train_segmentation.")
    p.add_argument("--param-budget-tolerance", type=float, default=0.2,
                   help="Forward --param-budget-tolerance to train_segmentation.")
    p.add_argument("--macs-mode", choices=["auto", "off"], default="auto",
                   help="Forward --macs-mode to train_segmentation.")
    p.add_argument("--skip-macs", action="store_true",
                   help="Forward --skip-macs to train_segmentation.")
    p.add_argument("--data-dir", type=str, default="datasets/processed/yolo-v3/v1")
    p.add_argument("--data-audit", choices=["off", "warn", "strict"], default=None,
                   help="Forward --data-audit to train_segmentation. Omit to use "
                        "the trainer default warning preflight.")
    p.add_argument("--data-audit-max-long-samples", type=int, default=None,
                   help="Forward --data-audit-max-long-samples to train_segmentation.")
    p.add_argument("--output-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/segmentation/detseg_output_seg")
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
    if args.lr_cnn is not None:
        cmd.extend(["--lr-cnn", str(args.lr_cnn)])
    if args.lr_transformer is not None:
        cmd.extend(["--lr-transformer", str(args.lr_transformer)])
    if args.lr_warmup_epochs is not None:
        cmd.extend(["--lr-warmup-epochs", str(args.lr_warmup_epochs)])
    if args.data_audit is not None:
        cmd.extend(["--data-audit", args.data_audit])
    if args.data_audit_max_long_samples is not None:
        cmd.extend(["--data-audit-max-long-samples", str(args.data_audit_max_long_samples)])
    if args.param_budget is not None:
        cmd.extend(["--param-budget", str(args.param_budget)])
        cmd.extend(["--param-budget-tolerance", str(args.param_budget_tolerance)])
    if args.skip_macs:
        cmd.append("--skip-macs")
    elif args.macs_mode != "auto":
        cmd.extend(["--macs-mode", args.macs_mode])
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
    _aggregate_results(output_dir, SEGMENTATION_SPEC)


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
