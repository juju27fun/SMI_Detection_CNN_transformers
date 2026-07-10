"""Standalone OOD evaluation entry point for Phase 4.

Loads a `*_best.pth` checkpoint produced by `train_detection.py` or
`train_segmentation.py`, splits the test (or val) set into in-distribution
and out-of-distribution samples by filename prefix, runs the OOD pipeline
(`compute_ood_scores_*` + `evaluate_ood`), and writes a JSON beside the
checkpoint with `noise_ood/*` keys following
`AGENTS.md` and `.agents/skills/detseg-metrics/SKILL.md`.

The training scripts currently save plain `state_dict` files (no wrapping
metadata). The model + task are inferred from the checkpoint filename
which follows the convention
`{model}-{task}-seed{seed}-{run_id}_best.pth`. Both `--task`,
`--backbone`, `--model` and `--seed` flags are available to override
filename parsing in case of non-standard names.

W&B is intentionally disabled this round (`--no-wandb` is the only mode
and is the default). The JSON keys still follow the `noise_ood/*`
naming so that a future Phase 5 inline integration can simply call
`run.summary.update(json_dict)`.

Usage
-----
    python -m detseg.run_ood \
        --checkpoint artifacts/SMI_Detection_CNN_transformers/detection/detseg_output/fcn1d-detection-seed42-run42_best.pth \
        --task detection \
        --data-dir datasets/processed/yolo-v3/v1 \
        --split test
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from datetime import datetime
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from detseg.data import SegmentationDataset, YoloSignalDataset, yolo_collate
from detseg.metrics import (
    compute_ood_scores_detection,
    compute_ood_scores_segmentation,
    evaluate_ood,
)
from detseg.models import build_detector, build_segmenter

DETECTION_BACKBONES = {
    "fcn1d", "resnet1d", "inception1d", "tcn1d",
    "swin1d", "conv1d_gap", "convnext1d",
}
SEGMENTATION_MODELS = {
    "phasenet", "ecg_delnet", "ed_tcn", "ms_tcn",
    "patchtst", "swin1d", "swin",
}
DETECTION_NUM_CLASSES = 3
SEGMENTATION_NUM_CLASSES = 4


# ───────────────────────────────────────────────────────────────────
# Filename parsing
# ───────────────────────────────────────────────────────────────────
_CKPT_RE = re.compile(
    r"^(?P<model>[a-z0-9_]+?)-(?P<task>detection|segmentation)"
    r"-seed(?P<seed>\d+)-(?P<run>[A-Za-z0-9_]+)_best$"
)
# Phase 3 onward: filenames encode the head (yolo|fcos|detr) instead of the
# literal "detection"; task is implied by the head being a detection head.
_CKPT_RE_HEAD = re.compile(
    r"^(?P<model>[a-z0-9_]+?)-(?P<head>yolo|fcos|detr)"
    r"-seed(?P<seed>\d+)-(?P<run>[A-Za-z0-9_]+)_best$"
)


def _parse_checkpoint_name(stem: str) -> dict:
    """Parse `{model}-{task|head}-seed{seed}-{run}_best` into a dict.

    Accepts both the legacy `{model}-detection-...` and the phase-3
    `{model}-{yolo|fcos|detr}-...` formats. Returns an empty dict on
    failure (caller must then rely on CLI args).
    """
    m = _CKPT_RE.match(stem)
    if m is not None:
        return {
            "model": m.group("model"),
            "task": m.group("task"),
            "seed": int(m.group("seed")),
            "run_id": m.group("run"),
        }
    m = _CKPT_RE_HEAD.match(stem)
    if m is not None:
        return {
            "model": m.group("model"),
            "task": "detection",
            "head": m.group("head"),
            "seed": int(m.group("seed")),
            "run_id": m.group("run"),
        }
    return {}


# ───────────────────────────────────────────────────────────────────
# Loaders
# ───────────────────────────────────────────────────────────────────
def _split_indices_by_prefix(filenames, noise_prefix: str) -> Tuple[list, list]:
    """Return (id_indices, ood_indices) from a list of pathlib.Path filenames."""
    id_idx, ood_idx = [], []
    for i, p in enumerate(filenames):
        name = p.name if hasattr(p, "name") else str(p)
        if name.startswith(noise_prefix):
            ood_idx.append(i)
        else:
            id_idx.append(i)
    return id_idx, ood_idx


def _build_detection_loaders(
    data_dir: str,
    split: str,
    noise_prefix: str,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, int, int]:
    dataset = YoloSignalDataset(f"{data_dir}/{split}", augment=False)
    id_idx, ood_idx = _split_indices_by_prefix(dataset.signal_files, noise_prefix)
    if not ood_idx:
        raise RuntimeError(
            f"No OOD samples found in {data_dir}/{split} with prefix {noise_prefix!r}."
        )
    id_loader = DataLoader(
        Subset(dataset, id_idx),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=yolo_collate,
    )
    ood_loader = DataLoader(
        Subset(dataset, ood_idx),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=yolo_collate,
    )
    return id_loader, ood_loader, len(id_idx), len(ood_idx)


def _build_segmentation_loaders(
    data_dir: str,
    split: str,
    noise_prefix: str,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, int, int]:
    dataset = SegmentationDataset(f"{data_dir}/{split}", augment=False)
    # SegmentationDataset wraps YoloSignalDataset; reach in for filenames.
    id_idx, ood_idx = _split_indices_by_prefix(
        dataset._inner.signal_files, noise_prefix
    )
    if not ood_idx:
        raise RuntimeError(
            f"No OOD samples found in {data_dir}/{split} with prefix {noise_prefix!r}."
        )
    id_loader = DataLoader(
        Subset(dataset, id_idx),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    ood_loader = DataLoader(
        Subset(dataset, ood_idx),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    return id_loader, ood_loader, len(id_idx), len(ood_idx)


# ───────────────────────────────────────────────────────────────────
# CLI
# ───────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone OOD evaluation (Phase 4).")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to a *_best.pth checkpoint from train_detection / train_segmentation.")
    p.add_argument("--task", type=str, default="auto",
                   choices=["detection", "segmentation", "auto"],
                   help="Auto = infer from checkpoint filename.")
    p.add_argument("--backbone", type=str, default=None,
                   help="Detection backbone name (overrides filename parse).")
    p.add_argument("--model", type=str, default=None,
                   help="Segmentation model name (overrides filename parse).")
    p.add_argument("--seed", type=int, default=None,
                   help="Seed value to record in the JSON (overrides filename parse).")
    p.add_argument("--data-dir", type=str, default="datasets/processed/yolo-v3/v1")
    p.add_argument("--split", type=str, default="test", choices=["test", "val"])
    p.add_argument("--noise-prefix", type=str, default="noise_test_",
                   help="Filename prefix that marks OOD samples (default: 'noise_test_').")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda"])
    p.add_argument("--output", type=str, default=None,
                   help="Output JSON path. Default: <ckpt_dir>/<ckpt_stem>_ood.json")
    p.add_argument("--head", type=str, default=None,
                   choices=["yolo", "fcos", "detr"],
                   help="Detection head (yolo|fcos|detr). Auto = infer from filename.")
    p.add_argument("--param-budget", type=int, default=None,
                   help="Re-instantiate the backbone via scale_to_budget(target=...) "
                        "to match a phase 3 checkpoint. Auto = read from sibling JSON.")
    p.add_argument("--runs-dir", type=str, default=None,
                   help="Directory containing the sibling {stem}.json. Defaults to "
                        "<ckpt_dir>/runs.")
    p.add_argument("--no-wandb", action="store_true",
                   help="No-op flag retained for parity with the training scripts.")
    return p


def _read_sibling_run_meta(ckpt_path: pathlib.Path, runs_dir: str | None) -> dict:
    """Find the sibling {stem-without-_best}.json for this checkpoint.

    Returns ``{}`` when not found. Used to recover head/param_budget that
    the original training run produced.
    """
    base = ckpt_path.stem
    if base.endswith("_best"):
        base = base[: -len("_best")]
    candidates = []
    if runs_dir is not None:
        candidates.append(pathlib.Path(runs_dir) / f"{base}.json")
    candidates.append(ckpt_path.parent / "runs" / f"{base}.json")
    candidates.append(ckpt_path.parent / f"{base}.json")
    for c in candidates:
        if c.is_file():
            try:
                with c.open() as f:
                    return json.load(f)
            except Exception:
                continue
    return {}


def _resolve_device(arg: str) -> torch.device:
    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _round_or_none(x):
    """Round finite floats to 6 decimals; return None for NaN/inf."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, 6)


def main():
    args = _build_parser().parse_args()
    ckpt_path = pathlib.Path(args.checkpoint).expanduser().resolve()
    if not ckpt_path.is_file():
        print(f"ERROR: checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    parsed = _parse_checkpoint_name(ckpt_path.stem)

    # Resolve task / model / seed (CLI overrides parse).
    task = args.task if args.task != "auto" else parsed.get("task")
    if task is None:
        print("ERROR: cannot infer --task from filename; pass --task explicitly.",
              file=sys.stderr)
        sys.exit(1)

    if task == "detection":
        backbone = args.backbone or parsed.get("model")
        if backbone is None:
            print("ERROR: cannot infer --backbone; pass --backbone explicitly.",
                  file=sys.stderr)
            sys.exit(1)
        if backbone not in DETECTION_BACKBONES:
            print(f"ERROR: unknown detection backbone {backbone!r}. "
                  f"Available: {sorted(DETECTION_BACKBONES)}", file=sys.stderr)
            sys.exit(1)
        model_name = backbone
    elif task == "segmentation":
        seg_model = args.model or parsed.get("model")
        if seg_model is None:
            print("ERROR: cannot infer --model; pass --model explicitly.",
                  file=sys.stderr)
            sys.exit(1)
        if seg_model not in SEGMENTATION_MODELS:
            print(f"ERROR: unknown segmentation model {seg_model!r}. "
                  f"Available: {sorted(SEGMENTATION_MODELS)}", file=sys.stderr)
            sys.exit(1)
        model_name = seg_model
    else:
        print(f"ERROR: unknown task {task!r}", file=sys.stderr)
        sys.exit(1)

    seed = args.seed if args.seed is not None else parsed.get("seed")

    device = _resolve_device(args.device)
    print(f"device={device}  task={task}  model={model_name}  ckpt={ckpt_path.name}")

    # ── Build the model and load weights ──
    if task == "detection":
        # Recover head + param_budget so the rebuilt detector matches the
        # checkpoint shapes. CLI args override; otherwise read from the
        # sibling {stem}.json training artefact.
        meta = _read_sibling_run_meta(ckpt_path, args.runs_dir)
        head = (args.head or parsed.get("head") or meta.get("head") or "yolo").lower()
        param_budget = args.param_budget if args.param_budget is not None else meta.get("param_budget")

        if param_budget is not None:
            from detseg.models import scale_to_budget
            backbone, _info = scale_to_budget(model_name, target_params=int(param_budget))
            model = build_detector(
                model_name, num_classes=DETECTION_NUM_CLASSES,
                head=head, backbone_instance=backbone,
            )
        else:
            model = build_detector(model_name, num_classes=DETECTION_NUM_CLASSES, head=head)
        print(f"  head={head}  param_budget={param_budget}")
    else:
        meta = _read_sibling_run_meta(ckpt_path, args.runs_dir)
        param_budget = args.param_budget if args.param_budget is not None else meta.get("param_budget")
        seg_kwargs = {}
        if model_name == "ecg_delnet":
            seg_kwargs = {
                "depth": int(meta.get("seg_depth", 4)),
                "base_width": int(meta.get("seg_width", 16)),
            }
        if param_budget is not None:
            from detseg.models import scale_segmenter_to_budget
            model, _info = scale_segmenter_to_budget(
                model_name,
                target_params=int(param_budget),
                tolerance=float(meta.get("param_budget_tolerance", 0.2)),
                extra_kwargs={"num_classes": SEGMENTATION_NUM_CLASSES, **seg_kwargs},
            )
        else:
            model = build_segmenter(
                model_name, num_classes=SEGMENTATION_NUM_CLASSES, **seg_kwargs,
            )
        print(f"  param_budget={param_budget}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Tolerate the future format where checkpoints become {"model_state": ...}.
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=True)
    model.train(False)
    model.to(device)

    # ── Build the two loaders ──
    if task == "detection":
        id_loader, ood_loader, n_id, n_ood = _build_detection_loaders(
            args.data_dir, args.split, args.noise_prefix,
            args.batch_size, args.num_workers,
        )
    else:
        id_loader, ood_loader, n_id, n_ood = _build_segmentation_loaders(
            args.data_dir, args.split, args.noise_prefix,
            args.batch_size, args.num_workers,
        )
    print(f"  n_id={n_id}  n_ood={n_ood}  noise_prefix={args.noise_prefix!r}")

    # ── Forward and score ──
    if task == "detection":
        id_scores = compute_ood_scores_detection(model, id_loader, device)
        ood_scores = compute_ood_scores_detection(model, ood_loader, device)
    else:
        id_scores = compute_ood_scores_segmentation(model, id_loader, device)
        ood_scores = compute_ood_scores_segmentation(model, ood_loader, device)

    metrics = evaluate_ood(id_scores, ood_scores)
    msp = metrics["msp"]
    energy = metrics["energy"]

    # ── Build the JSON record (noise_ood/* keys per metrics-conventions) ──
    result = {
        "checkpoint": str(ckpt_path),
        "task": task,
        "model": model_name,
        "seed": seed,
        "split": args.split,
        "noise_prefix": args.noise_prefix,
        "n_id": int(n_id),
        "n_ood": int(n_ood),
        "noise_ood/auroc_msp": _round_or_none(msp["auroc"]),
        "noise_ood/auroc_energy": _round_or_none(energy["auroc"]),
        "noise_ood/fpr95_msp": _round_or_none(msp["fpr95"]),
        "noise_ood/fpr95_energy": _round_or_none(energy["fpr95"]),
        "noise_ood/aupr_msp": _round_or_none(msp["aupr"]),
        "noise_ood/aupr_energy": _round_or_none(energy["aupr"]),
        "noise_ood/avg_max_softmax_id": _round_or_none(msp["avg_id"]),
        "noise_ood/avg_max_softmax_noise": _round_or_none(msp["avg_ood"]),
        "noise_ood/avg_energy_id": _round_or_none(energy["avg_id"]),
        "noise_ood/avg_energy_noise": _round_or_none(energy["avg_ood"]),
        "noise_ood/num_noise_samples": int(n_ood),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    if task == "segmentation" and "mean_entropy" in ood_scores:
        result["noise_ood/avg_entropy_noise"] = _round_or_none(
            float(np.mean(ood_scores["mean_entropy"]))
        )
        result["noise_ood/avg_entropy_id"] = _round_or_none(
            float(np.mean(id_scores["mean_entropy"]))
        )

    # ── Write JSON ──
    output_path = (
        pathlib.Path(args.output).expanduser().resolve()
        if args.output is not None
        else ckpt_path.with_name(f"{ckpt_path.stem}_ood.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    # ── Stdout summary ──
    def _fmt(v):
        return "  nan" if v is None else f"{v:.4f}"

    print(f"  {model_name} / {task} / {args.split}  | "
          f"n_id={n_id} n_ood={n_ood}")
    print(f"    MSP    AUROC={_fmt(result['noise_ood/auroc_msp'])}  "
          f"FPR@95={_fmt(result['noise_ood/fpr95_msp'])}")
    print(f"    Energy AUROC={_fmt(result['noise_ood/auroc_energy'])}  "
          f"FPR@95={_fmt(result['noise_ood/fpr95_energy'])}")
    print(f"  → {output_path}")


if __name__ == "__main__":
    main()
