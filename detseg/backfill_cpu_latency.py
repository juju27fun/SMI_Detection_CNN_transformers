"""Backfill ``latency_median_ms`` on existing run JSONs with a CPU measurement.

Old runs (pre-CPU-canonical) wrote ``latency_median_ms`` measured on the
training device (CUDA when available). This script reloads each
checkpoint, measures latency on torch CPU (single-thread, batch=1) using
``detseg.latency_bench.benchmark_torch``, and overwrites the bare keys
``latency_median_ms`` and ``latency_p95_ms`` in place. Adds
``latency_device="cpu"`` for traceability.

Idempotent: skips JSONs that already have ``latency_device == "cpu"``
unless ``--force``. The ``embed/latency_median_ms_*`` keys produced by
``detseg.postprocess`` are not touched.

Usage::

    python -m detseg.backfill_cpu_latency \
        --runs-dir artifacts/SMI_Detection_CNN_transformers/legacy/detseg_output_phase3/runs \
        --output-dir artifacts/SMI_Detection_CNN_transformers/legacy/detseg_output_phase3
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch
import torch.nn as nn

from detseg.latency_bench import benchmark_torch
from detseg.models import build_segmenter
from detseg.postprocess import rebuild_model as rebuild_detection_model


def _rebuild_segmenter(rec: dict, *, num_classes_default: int = 4) -> nn.Module:
    """Build a segmenter from a finished-run JSON.

    Old segmentation JSONs may omit ``num_classes`` / ``seg_depth`` /
    ``seg_width`` — fall back to factory defaults in that case.
    """
    name = rec["model"]
    nc = int(rec.get("num_classes") or num_classes_default)
    kwargs = {}
    for src, dst in (("seg_depth", "depth"), ("seg_width", "width")):
        v = rec.get(src)
        if v is not None:
            kwargs[dst] = int(v)
    return build_segmenter(name, num_classes=nc, **kwargs)


def _resolve_input_length(rec: dict, fallback: int) -> int:
    L = rec.get("input_length")
    if L is None or int(L) <= 0:
        return fallback
    return int(L)


def backfill_one(
    json_path: pathlib.Path,
    ckpt_dir: pathlib.Path,
    *,
    force: bool = False,
    default_input_length: int = 16384,
    n_warmup: int = 20,
    n_iters: int = 200,
) -> str:
    """Re-measure CPU latency for one run JSON. Returns a status string."""
    with open(json_path) as f:
        rec = json.load(f)

    if not force and rec.get("latency_device") == "cpu":
        return "skip"

    run_tag = rec.get("run_tag")
    if not run_tag:
        return "no_run_tag"

    ckpt = ckpt_dir / f"{run_tag}_best.pth"
    if not ckpt.exists():
        return "no_ckpt"

    task = rec.get("task", "detection")
    try:
        if task == "detection":
            model = rebuild_detection_model(
                rec, num_classes=int(rec.get("num_classes") or 3)
            )
        else:
            model = _rebuild_segmenter(rec)
        state = torch.load(ckpt.as_posix(), map_location="cpu", weights_only=True)
        # Latency is purely a function of architecture FLOPs, not weights.
        # Older checkpoints may predate the current architecture (missing
        # FPN projections, different head num_classes, etc.). Filter the
        # state_dict to keys that match in shape — what doesn't load stays
        # randomly initialised but executes the same forward pass.
        model_state = model.state_dict()
        compatible = {
            k: v for k, v in state.items()
            if k in model_state and model_state[k].shape == v.shape
        }
        result = model.load_state_dict(compatible, strict=False)
        n_missing = len(result.missing_keys)
        n_unexpected = len(result.unexpected_keys)
        n_dropped = len(state) - len(compatible)
        model.train(False)

        L = _resolve_input_length(rec, default_input_length)
        report = benchmark_torch(
            model, batch_size=1, input_length=L,
            device="cpu", n_warmup=n_warmup, n_iters=n_iters,
        )

        rec["latency_median_ms"] = round(report.median_ms, 4)
        rec["latency_p95_ms"] = round(report.p95_ms, 4)
        rec["latency_device"] = "cpu"
        if n_missing or n_unexpected or n_dropped:
            rec["latency_ckpt_load_strict"] = False
            rec["latency_ckpt_missing_keys"] = n_missing
            rec["latency_ckpt_unexpected_keys"] = n_unexpected
            rec["latency_ckpt_shape_mismatch_keys"] = n_dropped

        with open(json_path, "w") as f:
            json.dump(rec, f, indent=2)
        return "ok"
    except Exception as e:
        return f"fail:{type(e).__name__}:{str(e)[:80]}"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=str, required=True,
                   help="Directory containing {run_tag}.json files.")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Directory containing {run_tag}_best.pth checkpoints.")
    p.add_argument("--pattern", type=str, default="*.json",
                   help="Glob pattern under --runs-dir (default '*.json').")
    p.add_argument("--force", action="store_true",
                   help="Re-measure even if latency_device is already 'cpu'.")
    p.add_argument("--default-input-length", type=int, default=16384,
                   help="Fallback input_length for old JSONs missing the field.")
    p.add_argument("--n-warmup", type=int, default=20)
    p.add_argument("--n-iters", type=int, default=200)
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(list(argv) if argv else None)
    runs_dir = pathlib.Path(args.runs_dir)
    ckpt_dir = pathlib.Path(args.output_dir)

    if not runs_dir.exists():
        print(f"Missing runs dir: {runs_dir}")
        return 1

    jsons = sorted(runs_dir.glob(args.pattern))
    if not jsons:
        print(f"No JSONs under {runs_dir} matching {args.pattern!r}")
        return 1

    print(f"Backfilling CPU latency on {len(jsons)} JSONs from {runs_dir}")
    counts: dict[str, int] = {}
    t_global = time.time()
    for j in jsons:
        t0 = time.time()
        status = backfill_one(
            j, ckpt_dir,
            force=args.force,
            default_input_length=args.default_input_length,
            n_warmup=args.n_warmup, n_iters=args.n_iters,
        )
        dt = time.time() - t0
        bucket = status.split(":")[0]
        counts[bucket] = counts.get(bucket, 0) + 1
        print(f"  [{status}] {j.name} ({dt:.1f}s)")

    total = time.time() - t_global
    summary = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"\nDone in {total:.1f}s | {summary}")
    return 0 if counts.get("fail", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
