"""Orchestrate the detection benchmark: 4 backbones × N seeds.

Spawns one `python -m detseg.train_detection` subprocess per (backbone, seed).
After all runs finish (or `--aggregate-only` is set), loads all JSON results
in `output_dir/runs/` and writes:
  - `output_dir/summary.csv`  — one row per (backbone, seed)
  - `output_dir/summary_by_backbone.csv`  — aggregated mean/std across seeds
  - `output_dir/leaderboard.md`           — ranked table sorted by test mAP@0.5

Usage:
    # Full run (4 backbones × 3 seeds, online W&B)
    python -m detseg.run_all_detection --epochs 50

    # Offline W&B
    python -m detseg.run_all_detection --epochs 50 --wandb-offline

    # Subset of backbones
    python -m detseg.run_all_detection --backbones fcn1d,resnet1d --seeds 42,123

    # Re-aggregate without re-training
    python -m detseg.run_all_detection --aggregate-only
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

from detseg.benchmark_tables import DETECTION_SPEC, aggregate_results as _aggregate_results

DEFAULT_BACKBONES = (
    "fcn1d", "resnet1d", "inception1d", "tcn1d", "conv1d_gap",
    "swin1d", "convnext1d",
)
DEFAULT_SEEDS = (42, 123, 7)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Detection benchmark orchestrator.")
    p.add_argument("--backbones", type=str, default=",".join(DEFAULT_BACKBONES),
                   help="Comma-separated list of backbones.")
    p.add_argument("--head", type=str, default="yolo",
                   choices=["yolo", "fcos", "detr"],
                   help="Detection head (single) for every launched run. "
                        "Mutually exclusive with --heads.")
    p.add_argument("--heads", type=str, default=None,
                   help="Comma-separated list of heads, e.g. 'yolo,fcos,detr'. "
                        "Overrides --head when set; the grid becomes "
                        "backbones x heads x seeds.")
    p.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS),
                   help="Comma-separated list of seeds.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--param-budget", type=int, default=None,
                   help="If set, forwarded to train_detection so every backbone "
                        "is scaled to ~this many parameters for fair comparison.")
    p.add_argument("--amp", action="store_true",
                   help="Forward --amp to every launched run.")
    p.add_argument("--grad-clip-norm", type=float, default=None,
                   help="Forward --grad-clip-norm to every launched run.")
    p.add_argument("--lr-warmup-epochs", type=int, default=None,
                   help="Forward --lr-warmup-epochs to every launched run.")
    p.add_argument("--lr-cnn", type=float, default=None,
                   help="Forward --lr-cnn to every launched run (per-family LR).")
    p.add_argument("--lr-transformer", type=float, default=None,
                   help="Forward --lr-transformer to every launched run (per-family LR).")
    p.add_argument("--num-workers", type=int, default=None,
                   help="Forward --num-workers to every launched run.")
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
    p.add_argument("--data-dir", type=str, default="datasets/processed/yolo-v3/v1")
    p.add_argument("--data-audit", choices=["off", "warn", "strict"], default=None,
                   help="Forward --data-audit to train_detection. Omit to use "
                        "the trainer default warning preflight.")
    p.add_argument("--data-audit-max-long-samples", type=int, default=None,
                   help="Forward --data-audit-max-long-samples to train_detection.")
    p.add_argument("--output-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/detection/detseg_output")
    p.add_argument("--wandb-offline", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--aggregate-only", action="store_true",
                   help="Skip training; just load existing JSONs and re-aggregate.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip runs whose JSON result already exists.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands without executing them.")
    return p


def _run_one(backbone: str, head: str, seed: int, args) -> int:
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
        "--run-id", f"run{seed}",
    ]
    if args.param_budget is not None:
        cmd.extend(["--param-budget", str(args.param_budget)])
    if args.amp:
        cmd.append("--amp")
    if args.grad_clip_norm is not None:
        cmd.extend(["--grad-clip-norm", str(args.grad_clip_norm)])
    if args.lr_warmup_epochs is not None:
        cmd.extend(["--lr-warmup-epochs", str(args.lr_warmup_epochs)])
    if args.lr_cnn is not None:
        cmd.extend(["--lr-cnn", str(args.lr_cnn)])
    if args.lr_transformer is not None:
        cmd.extend(["--lr-transformer", str(args.lr_transformer)])
    if args.num_workers is not None:
        cmd.extend(["--num-workers", str(args.num_workers)])
    if args.data_audit is not None:
        cmd.extend(["--data-audit", args.data_audit])
    if args.data_audit_max_long_samples is not None:
        cmd.extend(["--data-audit-max-long-samples", str(args.data_audit_max_long_samples)])
    if args.wandb_offline:
        cmd.append("--wandb-offline")
    if args.no_wandb:
        cmd.append("--no-wandb")

    print(f"\n{'=' * 70}")
    print(f"  Running: backbone={backbone}  head={head}  seed={seed}")
    print(f"  Cmd: {' '.join(cmd)}")
    print(f"{'=' * 70}")
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


def _postprocess_one(backbone: str, head: str, seed: int, args) -> int:
    """Run detseg.postprocess on a single finished JSON."""
    run_tag = f"{backbone}-{head}-seed{seed}-run{seed}"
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
    _aggregate_results(output_dir, DETECTION_SPEC)


def main() -> int:
    args = _build_parser().parse_args()

    if args.aggregate_only:
        aggregate_results(args.output_dir)
        return 0

    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    heads = (
        [h.strip() for h in args.heads.split(",") if h.strip()]
        if args.heads else [args.head]
    )
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    runs_dir = pathlib.Path(args.output_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    total = len(backbones) * len(heads) * len(seeds)
    print(f"Plan: {len(backbones)} backbones x {len(heads)} heads x {len(seeds)} seeds = {total} runs")
    print(f"  Backbones: {backbones}")
    print(f"  Heads:     {heads}")
    print(f"  Seeds:     {seeds}")
    print(f"  Epochs:    {args.epochs}")
    print(f"  Postproc:  {bool(args.postprocess)}"
          + ("  (+ DeltaAP)" if args.postprocess_with_deltaap else ""))
    print(f"  Output:    {args.output_dir}")

    n_ok, n_fail, n_skip = 0, 0, 0
    for backbone in backbones:
        for head in heads:
            for seed in seeds:
                run_tag = f"{backbone}-{head}-seed{seed}-run{seed}"
                expected_json = runs_dir / f"{run_tag}.json"
                if args.skip_existing and expected_json.exists():
                    print(f"  [SKIP] {run_tag} (result exists)")
                    n_skip += 1
                    if args.postprocess:
                        _postprocess_one(backbone, head, seed, args)
                    continue
                rc = _run_one(backbone, head, seed, args)
                if rc == 0:
                    n_ok += 1
                    if args.postprocess:
                        _postprocess_one(backbone, head, seed, args)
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
