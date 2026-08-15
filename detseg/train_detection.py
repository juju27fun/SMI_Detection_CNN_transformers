"""YOLO 1D detection training entry point.

Trains a backbone + YoloHead1D detector on `datasets/processed/yolo-v3/v1/` with W&B logging,
cosine LR schedule, best-val checkpoint, and a post-test pass that reports
mAP@{0.3, 0.5, 0.7} plus efficiency metrics (params, MACs, latency, RAM,
state_dict size).

The W&B metric names follow `AGENTS.md` and `.agents/skills/detseg-metrics/SKILL.md`:
  - Per-epoch:   epoch, train/loss, val/loss, val/accuracy, epoch_time_sec,
                 learning_rate
  - Summary:     best_val_accuracy, best_epoch, total_training_time_sec,
                 final_val_accuracy, final_val_loss, model_size_params,
                 dataset_size
  - Test prefix: test/mAP@0.3, test/mAP@0.5, test/mAP@0.7, test/mAP_mean
  - Efficiency:  inference_latency_median_ms, peak_ram_mb, model_size_mb,
                 model_macs

By convention, `val/accuracy = val/mAP@0.5` so a single dashboard works for
both classification and detection runs in the `Detection_benchmark` project.

Usage:
    python -m detseg.train_detection \
        --backbone fcn1d --epochs 50 --batch-size 32 --seed 42 --wandb-offline
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import socket
import time
import warnings
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    import wandb
except ImportError:  # pragma: no cover - exercised on lean training envs.
    wandb = None

from detseg.data import AdaptiveBandpassDecimate, YoloSignalDataset, yolo_collate
from detseg.data.z8_wave8like import (
    guard_aware_development_metrics,
    load_join_guard_geometry,
    manifest_parity_validation_split,
    subset_sample_ids,
)
from detseg.losses import DETR1DLoss, FCOS1DLoss, Yolo1DLoss
from detseg.metrics import (
    compute_confusion_at_threshold,
    compute_map1d,
    compute_map1d_coco,
    compute_pr_curves_per_class,
    compute_prf_at_threshold,
    decode_detr_predictions,
    decode_fcos_predictions,
    decode_predictions,
    pick_best_f1_threshold,
    report_collar_f1_tight_loose,
)
from detseg.metrics.scale_analysis import collect_scale_metrics
from detseg.metrics.tide import compute_tide, compute_tide_dap
from detseg.models import build_detector, scale_to_budget
from detseg.preflight_data_gate import enforce_pretraining_gate
from detseg.training_common import (
    NullRun,
    WANDB_PROJECT,
    load_dataset_class_names,
    load_p0_profilers,
    make_optimizer,
    make_scheduler,
    optimizer_config_from_args,
    scheduler_config_from_args,
)

_SUPPORTS_FINAL_STRIDE = {"fcn1d", "inception1d", "tcn1d", "conv1d_gap"}

_PROFILERS = load_p0_profilers()
compute_model_macs = _PROFILERS["compute_model_macs"]
measure_inference_latency = _PROFILERS["measure_inference_latency"]
measure_model_size = _PROFILERS["measure_model_size"]
measure_peak_ram = _PROFILERS["measure_peak_ram"]

CLASS_NAMES = ["2um", "4um", "10um"]
NUM_CLASSES = 3


def remap_targets_class_agnostic(targets: list[torch.Tensor]) -> list[torch.Tensor]:
    """Copy targets and map every foreground class to the single event class."""
    remapped: list[torch.Tensor] = []
    for target in targets:
        current = target.clone()
        if current.numel():
            current[:, 0] = 0
        remapped.append(current)
    return remapped


def class_agnostic_yolo_collate(batch):
    """Preserve target geometry while applying the runtime event-class map."""
    signals, targets = yolo_collate(batch)
    return signals, remap_targets_class_agnostic(targets)


def _count_target_classes(dataset: YoloSignalDataset, num_classes: int) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.int64)
    for signal_path in dataset.signal_files:
        label_path = dataset.labels_dir / f"{signal_path.stem}.txt"
        if not label_path.is_file() or label_path.stat().st_size == 0:
            continue
        with label_path.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cid = int(float(line.split()[0]))
                if 0 <= cid < num_classes:
                    counts[cid] += 1
    return counts


def _balanced_class_weights(dataset: YoloSignalDataset, num_classes: int) -> torch.Tensor:
    counts = _count_target_classes(dataset, num_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"Cannot compute balanced class weights, missing class ids: {missing}")
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def _infer_decim_chunk_length(data_dir: str, native_length: int) -> int | None:
    """Infer the source-segment length for long-sequence decimation."""
    yaml_path = pathlib.Path(data_dir) / "dataset.yaml"
    if not yaml_path.exists():
        return None
    try:
        import yaml
    except ImportError:
        return None
    with yaml_path.open("r") as f:
        meta = yaml.safe_load(f) or {}
    signal_lengths = meta.get("signal_lengths") or {}
    source_segment = signal_lengths.get("source_segment")
    if source_segment is None:
        return None
    source_segment = int(source_segment)
    if 0 < source_segment < native_length and native_length % source_segment == 0:
        return source_segment
    return None


# ───────────────────────────────────────────────────────────────────
# Evaluation helpers
# ───────────────────────────────────────────────────────────────────
def _predictions_and_gts(model, loader, device, input_length, decode_fn):
    """Run the model over a loader and return (preds, gts) lists for mAP.

    ``decode_fn`` is a head-specific closure ``out -> list[list[(cls, score, l, r)]]``
    that knows the correct decoder (``decode_predictions`` / ``decode_fcos_predictions``
    / ``decode_detr_predictions``) and its arguments.
    """
    model.train(False)
    preds_all, gts_all = [], []
    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(device)
            out = model(signals)
            preds = decode_fn(out)
            preds_all.extend(preds)
            for tgt in targets:
                if tgt.numel() == 0:
                    gts_all.append([])
                else:
                    rows = []
                    for r in tgt:
                        cid = int(r[0].item())
                        cn = float(r[1].item())
                        wn = float(r[2].item())
                        l = (cn - wn / 2) * input_length
                        r2 = (cn + wn / 2) * input_length
                        rows.append((cid, l, r2))
                    gts_all.append(rows)
    return preds_all, gts_all


def _extended_test_metrics(
    val_preds, val_gts, test_preds, test_gts, input_length, num_classes,
    collar_mode: str = "absolute",
):
    """Compute the publication-track metrics on top of the baseline mAP.

    - COCO mAP@0.5, mAP@0.75, mAP@[0.5:0.95] on test.
    - F1-optimal operating threshold picked on val; reports per-class P/R/F1
      at that threshold on test (micro + macro).
    - Collar F1 at a tight (5 samples) and loose (input_length / 200) tolerance.
    - TIDE summary + DeltaAP on test at IoU=0.5.
    - Event-duration and event-density AP breakdowns on test.
    """
    coco = compute_map1d_coco(test_preds, test_gts, num_classes=num_classes)
    best_thresh, prf_best_val = pick_best_f1_threshold(
        val_preds, val_gts, num_classes=num_classes, iou_thresh=0.5,
    )
    prf_test = compute_prf_at_threshold(
        test_preds, test_gts, num_classes=num_classes,
        score_thresh=best_thresh, iou_thresh=0.5,
    )
    if collar_mode == "relative_duration":
        # Relative collars are fractions of GT duration, matching sed_eval.
        # Tight ≈ ±10 % of each event, loose ≈ ±20 %.
        tight_collar = 0.10
        loose_collar = 0.20
    else:
        tight_collar = 5.0
        loose_collar = max(input_length / 200.0, 10.0)
    collar = report_collar_f1_tight_loose(
        test_preds, test_gts, num_classes=num_classes,
        tight_collar=tight_collar, loose_collar=loose_collar,
        score_thresh=best_thresh,
        collar_mode=collar_mode,
    )
    tide_summary = compute_tide(
        test_preds, test_gts, num_classes=num_classes, main_iou=0.5,
    )
    tide_dap = compute_tide_dap(
        test_preds, test_gts, num_classes=num_classes, iou_thresh=0.5,
    )
    scale = collect_scale_metrics(
        test_preds, test_gts, num_classes=num_classes,
        iou_thresholds=(0.3, 0.5, 0.7),
    )
    pr_curves = compute_pr_curves_per_class(
        test_preds, test_gts, num_classes=num_classes, iou_thresh=0.5,
    )
    confusion = compute_confusion_at_threshold(
        test_preds, test_gts, num_classes=num_classes,
        score_thresh=best_thresh, iou_thresh=0.5,
    )
    return {
        "coco": coco,
        "f1_operating_threshold_val": best_thresh,
        "prf_val_at_best": prf_best_val,
        "prf_test_at_best": prf_test,
        "collar_f1": collar,
        "tide": {
            "counts": tide_summary["counts"],
            "fractions": tide_summary["fractions"],
            "per_class_counts": tide_summary["per_class_counts"],
            "total_predictions": tide_summary["total_predictions"],
            "total_ground_truths": tide_summary["total_ground_truths"],
        },
        "tide_dap": tide_dap,
        "scale": scale,
        "pr_curves": pr_curves,
        "confusion": confusion.tolist(),
    }


def _evaluate(model, loader, compute_loss_fn, decode_fn, device, input_length, num_classes):
    """Compute val loss + mAP in a single pass (but two loops, for clarity)."""
    model.train(False)
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(device)
            out = model(signals)
            loss, _ = compute_loss_fn(out, targets)
            total_loss += float(loss.item())
            n_batches += 1
    val_loss = total_loss / max(n_batches, 1)

    preds, gts = _predictions_and_gts(
        model, loader, device, input_length, decode_fn
    )
    m = compute_map1d(
        preds, gts, num_classes=num_classes, iou_thresholds=(0.3, 0.5, 0.7),
    )
    return val_loss, m, preds, gts


# ───────────────────────────────────────────────────────────────────
# Argument parsing
# ───────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="YOLO 1D detection training.")
    # Model
    p.add_argument("--backbone", type=str, default="fcn1d",
                   choices=["fcn1d", "resnet1d", "inception1d", "tcn1d",
                            "conv1d_gap", "swin1d", "convnext1d", "patchtst",
                            "patchtst_pretrained", "moment_official"])
    p.add_argument("--head", type=str, default="yolo",
                   choices=["yolo", "fcos", "detr"],
                   help="Detection head: yolo (single-scale legacy), fcos (multi-scale "
                        "per-level cls/reg/ctr), detr (set prediction, no NMS).")
    p.add_argument("--num-queries", type=int, default=30,
                   help="Only for --head detr: number of learned object queries.")
    p.add_argument("--fcos-use-fpn", action="store_true", default=True,
                   help="Only for --head fcos: add a top-down FPN-1D between backbone and head.")
    p.add_argument("--no-fcos-fpn", dest="fcos_use_fpn", action="store_false",
                   help="Disable the FCOS FPN.")
    p.add_argument("--final-stride", type=int, default=32,
                   help="Stride of the backbone reducer (ignored for resnet1d/swin1d/convnext1d, which have native strides).")
    p.add_argument("--param-budget", type=int, default=None,
                   help="Target trainable-parameter count. When set, the backbone is "
                        "scaled via scale_to_budget so cross-backbone comparisons are "
                        "at matched capacity. Typical values: 500000, 2000000, 10000000.")
    p.add_argument("--param-budget-tolerance", type=float, default=0.2,
                   help="Acceptable relative deviation around --param-budget (default 0.2 = ±20%%).")
    # Data
    p.add_argument("--data-dir", type=str, default="datasets/processed/yolo-v3/v1")
    p.add_argument(
        "--dataset-id",
        type=str,
        default=None,
        help="Resolve the input through the workspace dataset registry, e.g. name@v4. "
        "When provided it replaces --data-dir and is recorded in the result.",
    )
    p.add_argument(
        "--dataset-manifest-sha256",
        type=str,
        default=None,
        help="Optional exact registry-manifest hash required for --dataset-id.",
    )
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--data-audit", choices=["off", "warn", "strict"], default="warn",
                   help="Run the non-destructive pre-training data gate. "
                        "Default warn surfaces issues; strict fails before training.")
    p.add_argument("--data-audit-max-long-samples", type=int, default=64,
                   help="Maximum long-sequence samples per split audited by the "
                        "training preflight gate. Use 0 for a full long audit.")
    p.add_argument("--decim-factor", type=int, default=1,
                   help="Stride-decimation factor applied via AdaptiveBandpassDecimate "
                        "(FFT bandpass + strided slicing). 1 disables the transform "
                        "(default). Must divide --native-length exactly.")
    p.add_argument("--native-length", type=int, default=65536,
                   help="Pre-decimation signal length (samples). Default 65536 matches "
                        "the long-sequence dataset (nseq=4 x 16384). Use 16384 for the "
                        "single-segment dataset.")
    p.add_argument("--decim-segment-length", type=int, default=None,
                   help="Optional native-domain source segment length for decimation. "
                        "When omitted, train_detection reads dataset.yaml "
                        "signal_lengths.source_segment when available. Filtering each "
                        "source segment independently avoids FFT leakage across "
                        "artificial joins in data/yolo/legacy/yolo_dataset_long.")
    p.add_argument(
        "--target-mode",
        choices=["multiclass", "class_agnostic"],
        default="multiclass",
        help="Runtime target contract. class_agnostic maps every GT to event=0 "
        "and disables the YOLO classification loss.",
    )
    # Training
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3,
                   help="Base LR. If both --lr-cnn and --lr-transformer are set, this is ignored.")
    p.add_argument("--lr-cnn", type=float, default=None,
                   help="Per-family LR for CNN parameters. Defaults to --lr.")
    p.add_argument("--lr-transformer", type=float, default=None,
                   help="Per-family LR for transformer parameters (attention modules, object queries). "
                        "Defaults to --lr / 20 (i.e. 1e-4 when --lr=2e-3), which matches standard DETR recipes.")
    p.add_argument("--lr-warmup-epochs", type=int, default=0,
                   help="Linear warmup over the first N epochs before cosine. Recommended ≥3 for DETR.")
    p.add_argument("--init-from-classif", type=str, default=None,
                   help="Path to a P0 classification checkpoint to warm-start the detection backbone. "
                        "Classifier-head weights are skipped automatically.")
    p.add_argument("--patchtst-pretrained-mode", choices=["linear_probe", "full"],
                   default="linear_probe",
                   help="Only for --backbone patchtst_pretrained: freeze the HF encoder "
                        "for a linear probe or fine-tune it end-to-end.")
    p.add_argument("--patchtst-pretrained-cache-dir", type=str, default=None,
                   help="Optional Hugging Face cache dir for patchtst_pretrained.")
    p.add_argument("--moment-official-mode", choices=["linear_probe", "full"],
                   default="linear_probe",
                   help="Only for --backbone moment_official: freeze the MOMENT encoder "
                        "for a linear probe or fine-tune it end-to-end.")
    p.add_argument("--moment-official-cache-dir", type=str, default=None,
                   help="Optional Hugging Face cache dir for moment_official.")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip-norm", type=float, default=1.0,
                   help="Max L2 norm for gradient clipping. 0 disables clipping. "
                        "Strongly recommended for DETR and Swin.")
    p.add_argument("--amp", action="store_true",
                   help="Enable mixed-precision training (bf16 by default on "
                        "CUDA). Eval stays in fp32 so mAP is comparable with "
                        "fp32 runs.")
    p.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16",
                   help="Autocast dtype when --amp is set. bf16 (default) needs "
                        "no loss scaler on Ampere+. fp16 uses torch.amp.GradScaler.")
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adamw")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--scheduler", choices=["none", "cosine", "plateau"], default="cosine")
    p.add_argument("--patience", type=int, default=0,
                   help="Early stopping patience (0 = disabled).")
    p.add_argument("--log-every-batches", type=int, default=0,
                   help="Emit training progress every N batches (0 disables).")
    # Loss — YOLO head
    p.add_argument("--pos-weight", type=float, default=None,
                   help="BCE positive weight for objectness (yolo head). None = auto from batch.")
    p.add_argument("--class-weights", choices=["none", "balanced"], default="none",
                   help="Class weighting for positive-cell classification loss. "
                        "Use balanced for strongly imbalanced 4-class datasets.")
    p.add_argument("--lambda-obj", type=float, default=1.0, help="YOLO objectness weight.")
    p.add_argument("--lambda-cls", type=float, default=0.5,
                   help="Classification weight. Used by all heads.")
    p.add_argument("--lambda-box", type=float, default=5.0, help="YOLO box regression weight.")
    # Loss — FCOS head
    p.add_argument("--lambda-bbox", type=float, default=1.0,
                   help="FCOS IoU regression weight.")
    p.add_argument("--lambda-ctr", type=float, default=1.0,
                   help="FCOS centerness weight.")
    # Loss — DETR head
    p.add_argument("--lambda-l1", type=float, default=5.0,
                   help="DETR L1 box regression weight.")
    p.add_argument("--lambda-giou", type=float, default=2.0,
                   help="DETR 1D-IoU box regression weight.")
    p.add_argument("--no-object-weight", type=float, default=0.1,
                   help="DETR cross-entropy downweight on the background class.")
    # Decoding
    p.add_argument("--score-thresh", type=float, default=0.3)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--latency-warmup", type=int, default=20,
                   help="CPU latency warmup iterations used in the final efficiency report.")
    p.add_argument("--latency-runs", type=int, default=200,
                   help="CPU latency measurement iterations used in the final efficiency report.")
    p.add_argument("--collar-mode", choices=["absolute", "relative_duration"],
                   default="absolute",
                   help="Tolerance metric mode. 'absolute' uses fixed sample counts "
                        "(default, legacy). 'relative_duration' expresses the collar "
                        "as a fraction of each GT duration, matching sed_eval.")
    p.add_argument("--defer-test", action="store_true",
                   help="Train and select the best checkpoint from validation, but do not "
                        "run the held-out test split or write test metrics. Use this when "
                        "calibration or a prespecified validation-only iteration must be "
                        "frozen before the test is touched.")
    p.add_argument(
        "--development-group-split",
        choices=["none", "manifest_parity"],
        default="none",
        help="Optionally split val by source-disjoint manifest group parity. "
        "Even groups select the checkpoint/threshold; odd groups are read only "
        "for the final development report.",
    )
    p.add_argument(
        "--join-guard-objectness",
        choices=["off", "yaml"],
        default="off",
        help="For YOLO, ignore objectness cells intersecting join guards declared "
        "in dataset.yaml. Classification and box losses remain positive-only.",
    )
    # Bookkeeping
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", type=str, default="run1")
    p.add_argument("--output-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/detection/detseg_output")
    p.add_argument("--wandb-offline", action="store_true")
    p.add_argument("--no-wandb", action="store_true",
                   help="Disable W&B entirely (dry-run).")
    return p


# ───────────────────────────────────────────────────────────────────
# Factories
# ───────────────────────────────────────────────────────────────────
def _create_optimizer(model, args):
    return make_optimizer(model, optimizer_config_from_args(args))


def _create_scheduler(optimizer, args):
    return make_scheduler(optimizer, scheduler_config_from_args(args))


def _result_backbone_name(args) -> str:
    if args.backbone == "patchtst" and args.param_budget is not None:
        return "patchtst_compact"
    if args.backbone == "patchtst_pretrained":
        if args.patchtst_pretrained_mode == "linear_probe":
            return "patchtst_pretrained_frozen"
        return "patchtst_pretrained_full"
    if args.backbone == "moment_official":
        if args.moment_official_mode == "linear_probe":
            return "moment_official_frozen"
        return "moment_official_full"
    return args.backbone


# ───────────────────────────────────────────────────────────────────
# Reproducibility helpers
# ───────────────────────────────────────────────────────────────────
def _seed_worker(worker_id: int) -> None:
    """DataLoader worker init: derive a deterministic seed from torch's base seed.

    PyTorch sets ``base_seed = initial_seed``; numpy/random used inside a
    worker must be re-seeded manually, otherwise each worker shares the
    parent's RNG state at fork time and consumes it non-deterministically.
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)


# ───────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────
def main():
    args = _build_parser().parse_args()
    dataset_registry = None
    if args.dataset_id:
        from internship_workspace.config import Workspace
        from internship_workspace.datasets import resolve_path, select_record

        dataset_name, separator, dataset_version = args.dataset_id.partition("@")
        workspace = Workspace.load()
        record = select_record(
            workspace,
            dataset_name,
            dataset_version if separator else None,
        )
        if (
            args.dataset_manifest_sha256
            and record.payload.get("manifest_sha256") != args.dataset_manifest_sha256
        ):
            raise ValueError(
                f"registry manifest mismatch for {record.key}: expected "
                f"{args.dataset_manifest_sha256}, got "
                f"{record.payload.get('manifest_sha256')}"
            )
        args.data_dir = str(resolve_path(workspace, record))
        args.dataset_id = record.key
        dataset_registry = record.payload
        print(
            f"dataset={record.key} status={record.payload['status']} "
            f"manifest_sha256={record.payload.get('manifest_sha256')}"
        )
    dataset_class_names = load_dataset_class_names(args.data_dir, CLASS_NAMES)
    if args.target_mode == "class_agnostic":
        if args.head != "yolo":
            raise ValueError("--target-mode class_agnostic is supported only for YOLO")
        class_names = ["event"]
        num_classes = 1
        effective_lambda_cls = 0.0
    else:
        class_names = dataset_class_names
        num_classes = len(class_names)
        effective_lambda_cls = float(args.lambda_cls)
    max_long_samples = (
        None if args.data_audit_max_long_samples == 0
        else args.data_audit_max_long_samples
    )
    data_audit_report = enforce_pretraining_gate(
        data_dir=args.data_dir,
        mode=args.data_audit,
        decim_factor=args.decim_factor,
        native_length=args.native_length,
        decim_segment_length=args.decim_segment_length,
        max_long_samples_per_split=max_long_samples,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # cuDNN determinism: at the cost of some throughput, guarantees that two
    # runs with the same seed produce bit-identical outputs.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    hardware = {
        "device": str(device),
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "cuda_total_memory_mb": (
            round(torch.cuda.get_device_properties(device).total_memory / (1024**2), 3)
            if device.type == "cuda"
            else None
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "slurm_cluster_name": os.environ.get("SLURM_CLUSTER_NAME"),
        "slurm_job_gpus": os.environ.get("SLURM_JOB_GPUS"),
        "slurm_gpus_on_node": os.environ.get("SLURM_GPUS_ON_NODE"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
    }

    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ──
    decim_transform = None
    decim_segment_length = None
    if args.decim_factor > 1:
        decim_segment_length = (
            args.decim_segment_length
            if args.decim_segment_length is not None
            else _infer_decim_chunk_length(args.data_dir, args.native_length)
        )
        if decim_segment_length is None:
            warnings.warn(
                "D>1 decimation is using global FFT filtering because no "
                "decim_segment_length was provided or inferred from "
                "dataset.yaml. Long-sequence datasets should record "
                "signal_lengths.source_segment and use chunked filtering to "
                "avoid leakage across artificial joins.",
                RuntimeWarning,
            )
        decim_transform = AdaptiveBandpassDecimate(
            target_length=args.native_length // args.decim_factor,
            native_length=args.native_length,
            chunk_length=decim_segment_length,
        )
        print(f"  decim transform: {decim_transform}")

    train_set = YoloSignalDataset(
        f"{args.data_dir}/train", augment=True, aug_seed=args.seed,
        transform=decim_transform,
    )
    base_val_set = YoloSignalDataset(
        f"{args.data_dir}/val", augment=False, transform=decim_transform,
    )
    val_set = base_val_set
    development_report_set = None
    development_split = None
    if args.development_group_split == "manifest_parity":
        if not args.defer_test:
            raise ValueError(
                "--development-group-split manifest_parity requires --defer-test"
            )
        val_set, development_report_set, development_split = (
            manifest_parity_validation_split(
                base_val_set,
                pathlib.Path(args.data_dir) / "manifest.csv",
            )
        )
    test_set = None
    if not args.defer_test:
        test_set = YoloSignalDataset(
            f"{args.data_dir}/test", augment=False, transform=decim_transform,
        )
    test_count = len(test_set) if test_set is not None else "deferred"
    print(f"train={len(train_set)}  val={len(val_set)}  test={test_count}")
    if development_report_set is not None:
        print(
            "development split: "
            f"selection={len(val_set)} report={len(development_report_set)} "
            f"cross_sources={development_split['cross_partition_source_ids']}"
        )
    print(f"classes={num_classes}: {class_names}")
    class_weight_tensor = None
    class_weights_json = None
    if args.class_weights == "balanced" and args.target_mode == "multiclass":
        class_weight_tensor = _balanced_class_weights(train_set, num_classes)
        class_weights_json = {
            class_names[idx]: float(class_weight_tensor[idx])
            for idx in range(num_classes)
        }
        print(f"class_weights={class_weights_json}")
    elif args.target_mode == "class_agnostic":
        print("target_mode=class_agnostic: runtime remap enabled, lambda_cls=0")

    # Deterministic shuffling: bind a seeded Generator to the train loader,
    # and install worker_init_fn on every loader so worker-local RNGs
    # (numpy, random) are reseeded per worker id.
    loader_gen = torch.Generator()
    loader_gen.manual_seed(args.seed)
    collate_fn = (
        class_agnostic_yolo_collate
        if args.target_mode == "class_agnostic"
        else yolo_collate
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, drop_last=True,
        worker_init_fn=_seed_worker, generator=loader_gen,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        worker_init_fn=_seed_worker,
    )
    test_loader = None
    if test_set is not None:
        test_loader = DataLoader(
            test_set, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_fn,
            worker_init_fn=_seed_worker,
        )
    development_report_loader = None
    if development_report_set is not None:
        development_report_loader = DataLoader(
            development_report_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            worker_init_fn=_seed_worker,
        )

    input_length = train_set[0][0].shape[-1]
    result_backbone = _result_backbone_name(args)

    # ── Model ──
    backbone_kwargs = (
        {"final_stride": args.final_stride}
        if args.backbone in _SUPPORTS_FINAL_STRIDE
        else {}
    )
    if args.backbone == "patchtst_pretrained":
        backbone_kwargs.update(
            {
                "input_length": input_length,
                "finetune_mode": args.patchtst_pretrained_mode,
            }
        )
        if args.patchtst_pretrained_cache_dir:
            backbone_kwargs["cache_dir"] = args.patchtst_pretrained_cache_dir
    if args.backbone == "moment_official":
        backbone_kwargs.update(
            {
                "input_length": input_length,
                "finetune_mode": args.moment_official_mode,
            }
        )
        if args.moment_official_cache_dir:
            backbone_kwargs["cache_dir"] = args.moment_official_cache_dir
    budget_info = None
    if args.param_budget is not None:
        backbone_module, budget_info = scale_to_budget(
            args.backbone,
            target_params=args.param_budget,
            tolerance=args.param_budget_tolerance,
            extra_kwargs=backbone_kwargs,
        )
        print(
            f"  param-budget: target={args.param_budget:,}  "
            f"achieved={budget_info['params']:,}  "
            f"knob={budget_info['knob_value']:.3g}  iters={budget_info['iters']}"
        )
        model = build_detector(
            args.backbone, num_classes=num_classes,
            head=args.head, num_queries=args.num_queries, use_fpn=args.fcos_use_fpn,
            backbone_instance=backbone_module,
        ).to(device)
    else:
        model = build_detector(
            args.backbone, num_classes=num_classes,
            head=args.head, num_queries=args.num_queries, use_fpn=args.fcos_use_fpn,
            **backbone_kwargs,
        ).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    frozen_params = total_params - trainable_params
    # Keep ``num_params`` as the historical trainable-parameter field used by
    # budgets and downstream aggregation.
    num_params = trainable_params
    # Unified "strides" view across heads — used for config logging and for
    # head-agnostic decoder/loss wiring below.
    if hasattr(model, "strides"):
        strides_tuple = tuple(int(s) for s in model.strides)
    elif hasattr(model, "stride"):
        strides_tuple = (int(model.stride),)
    else:
        strides_tuple = tuple(int(s) for s in model.backbone.strides)
    stride = strides_tuple[-1]
    print(
        f"model: {result_backbone}+{args.head} detector | "
        f"trainable_params={trainable_params:,} | total_params={total_params:,} | "
        f"strides={strides_tuple}"
    )

    # Optional classification-phase warm start — skips classifier head weights.
    if args.init_from_classif:
        from detseg.training_policies import load_classif_pretrain
        info = load_classif_pretrain(model.backbone, args.init_from_classif)
        print(
            f"  pretrain: matched={info['matched']} skipped={info['skipped']} "
            f"missing={info['missing']} from {args.init_from_classif}"
        )

    # MACs (pre-training so cheap)
    try:
        model_macs = compute_model_macs(model, (1, 1, input_length), device)
    except Exception as e:
        print(f"  MACs: skipped ({e})")
        model_macs = None

    # ── Loss / decode — head-specific ──
    join_guard_geometry = None
    objectness_valid_mask = None
    if args.join_guard_objectness == "yaml":
        if args.head != "yolo":
            raise ValueError("--join-guard-objectness yaml is supported only for YOLO")
        join_guard_geometry = load_join_guard_geometry(args.data_dir)
        if join_guard_geometry is None:
            raise ValueError("dataset.yaml does not declare a valid join guard geometry")
        if join_guard_geometry.input_length != input_length:
            raise ValueError(
                f"join geometry input length {join_guard_geometry.input_length} "
                f"!= model input length {input_length}"
            )
        objectness_valid_mask = join_guard_geometry.objectness_valid_mask(
            num_cells=input_length // stride,
            stride=stride,
            device=device,
        )
        print(
            "join guard objectness: "
            f"ignored={int((~objectness_valid_mask).sum().item())}/"
            f"{objectness_valid_mask.numel()} cells"
        )

    if args.head == "yolo":
        loss_fn = Yolo1DLoss(
            num_classes=num_classes,
            lambda_obj=args.lambda_obj,
            lambda_cls=effective_lambda_cls,
            lambda_box=args.lambda_box,
            pos_weight=args.pos_weight,
            class_weights=class_weight_tensor,
        )

        def compute_loss(out, targets):
            return loss_fn(
                out,
                targets,
                input_length=input_length,
                stride=stride,
                objectness_valid_mask=objectness_valid_mask,
            )

        def make_decode(score_thresh):
            return lambda out: decode_predictions(
                out, input_length=input_length, stride=stride,
                num_classes=num_classes, score_thresh=score_thresh,
            )
    elif args.head == "fcos":
        loss_fn = FCOS1DLoss(
            num_classes=num_classes, strides=strides_tuple,
            lambda_cls=args.lambda_cls, lambda_bbox=args.lambda_bbox,
            lambda_ctr=args.lambda_ctr,
        )

        def compute_loss(out, targets):
            return loss_fn(out, targets, input_length=input_length)

        def make_decode(score_thresh):
            return lambda out: decode_fcos_predictions(
                out, strides=strides_tuple, input_length=input_length,
                num_classes=num_classes, score_thresh=score_thresh,
                nms_iou=args.nms_iou,
            )
    elif args.head == "detr":
        loss_fn = DETR1DLoss(
            num_classes=num_classes,
            lambda_cls=args.lambda_cls, lambda_l1=args.lambda_l1,
            lambda_giou=args.lambda_giou, no_object_weight=args.no_object_weight,
        )

        def compute_loss(out, targets):
            return loss_fn(out, targets)

        def make_decode(score_thresh):
            return lambda out: decode_detr_predictions(
                out, input_length=input_length, num_classes=num_classes,
                score_thresh=score_thresh,
            )
    else:
        raise ValueError(f"Unknown head {args.head!r}")

    loss_fn = loss_fn.to(device)
    decode_train = make_decode(args.score_thresh)
    decode_permissive = make_decode(0.01)

    optimizer = _create_optimizer(model, args)
    scheduler = _create_scheduler(optimizer, args)

    # ── Mixed precision ──
    amp_enabled = bool(args.amp) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    # fp16 needs dynamic loss scaling; bf16 has the same exponent range as
    # fp32 and does not. The scaler is a no-op when disabled.
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))
    if amp_enabled:
        print(f"  AMP: dtype={args.amp_dtype}  scaler={'fp16' if scaler.is_enabled() else 'off'}")

    # ── W&B ──
    if args.decim_factor > 1:
        run_tag = (
            f"{result_backbone}-{args.head}-D{args.decim_factor}-"
            f"seed{args.seed}-{args.run_id}"
        )
    else:
        run_tag = f"{result_backbone}-{args.head}-seed{args.seed}-{args.run_id}"
    config = {
        "model_name": result_backbone,
        "model_size_params": num_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "frozen_params": frozen_params,
        "model_macs": model_macs,
        "dataset": args.dataset_id or args.data_dir,
        "dataset_path": args.data_dir,
        "dataset_registry": dataset_registry,
        "data_audit_status": data_audit_report["status"],
        "dataset_size": len(train_set),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "patience": args.patience,
        "task": "detection",
        "backbone": result_backbone,
        "backbone_factory": args.backbone,
        "head": args.head,
        "stride": stride,
        "strides": list(strides_tuple),
        "input_length": input_length,
        "decim_factor": args.decim_factor,
        "decim_segment_length": decim_segment_length,
        "native_length": args.native_length,
        "num_classes": num_classes,
        "class_names": class_names,
        "dataset_class_names": dataset_class_names,
        "target_mode": args.target_mode,
        "hardware": hardware,
        "class_weights_mode": args.class_weights,
        "class_weights": class_weights_json,
        "scheduler": args.scheduler,
        "weight_decay": args.weight_decay,
        "grad_clip_norm": args.grad_clip_norm,
        "amp": bool(args.amp),
        "amp_dtype": args.amp_dtype,
        # YOLO-specific
        "lambda_obj": args.lambda_obj,
        "lambda_cls": effective_lambda_cls,
        "lambda_box": args.lambda_box,
        # FCOS-specific
        "lambda_bbox": args.lambda_bbox,
        "lambda_ctr": args.lambda_ctr,
        # DETR-specific
        "lambda_l1": args.lambda_l1,
        "lambda_giou": args.lambda_giou,
        "no_object_weight": args.no_object_weight,
        "num_queries": args.num_queries,
        "score_thresh": args.score_thresh,
        "nms_iou": args.nms_iou,
        "collar_mode": args.collar_mode,
        "final_stride": args.final_stride,
        "param_budget": args.param_budget,
        "param_budget_achieved": budget_info["params"] if budget_info else None,
        "param_budget_knob_value": budget_info["knob_value"] if budget_info else None,
        "patchtst_pretrained_mode": (
            args.patchtst_pretrained_mode if args.backbone == "patchtst_pretrained" else None
        ),
        "moment_official_mode": (
            args.moment_official_mode if args.backbone == "moment_official" else None
        ),
        "development_group_split": args.development_group_split,
        "development_split": development_split,
        "join_guard_objectness": args.join_guard_objectness,
        "join_guard_geometry": (
            join_guard_geometry.to_dict() if join_guard_geometry is not None else None
        ),
        "ignored_objectness_cells": (
            int((~objectness_valid_mask).sum().item())
            if objectness_valid_mask is not None
            else 0
        ),
    }
    pretrained_metadata = getattr(getattr(model, "backbone", model), "pretrained_metadata", None)
    if pretrained_metadata is not None:
        config["pretrained_metadata"] = pretrained_metadata

    if args.no_wandb:
        run = NullRun()
    else:
        if wandb is None:
            raise RuntimeError("wandb is not installed; rerun with --no-wandb")
        mode = "offline" if args.wandb_offline else "online"
        run = wandb.init(
            project=WANDB_PROJECT,
            config=config,
            group=args.backbone,
            tags=["detection", result_backbone, args.head, f"seed{args.seed}"],
            name=run_tag,
            job_type="training",
            mode=mode,
        )
        run.define_metric("epoch")
        run.define_metric("train/*", step_metric="epoch")
        run.define_metric("val/*", step_metric="epoch")
        run.define_metric("val/accuracy", summary="max", goal="maximize")
        run.define_metric("val/loss", summary="min", goal="minimize")

    run.summary["model_size_params"] = num_params
    run.summary["trainable_params"] = trainable_params
    run.summary["total_params"] = total_params
    run.summary["frozen_params"] = frozen_params
    run.summary["dataset_size"] = len(train_set)
    run.summary["decim_factor"] = args.decim_factor
    run.summary["decim_segment_length"] = decim_segment_length
    run.summary["native_length"] = args.native_length
    if model_macs is not None:
        run.summary["model_macs"] = model_macs

    # ── Training loop ──
    best_val_acc = float("-inf")   # val/accuracy = val/mAP@0.5
    best_epoch = 0
    epochs_without_improvement = 0
    total_start = time.time()
    val_loss = float("nan")
    val_map50 = 0.0
    history: list[dict[str, float | int]] = []

    ckpt_path = output_dir / f"{run_tag}_best.pth"

    print(f"\nTraining for {args.epochs} epochs...")
    print("-" * 60)

    for epoch in range(args.epochs):
        epoch_start = time.time()

        model.train()
        run_loss = 0.0
        run_parts: dict[str, float] = {}
        n_batches = 0
        for batch_idx, (signals, targets) in enumerate(train_loader, start=1):
            signals = signals.to(device)
            optimizer.zero_grad()
            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    out = model(signals)
                    total, parts = compute_loss(out, targets)
                scaler.scale(total).backward()
                if args.grad_clip_norm > 0:
                    # Unscale so the clip norm is computed on the true gradient
                    # magnitudes, not the scaled ones.
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=args.grad_clip_norm,
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(signals)
                total, parts = compute_loss(out, targets)
                total.backward()
                if args.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=args.grad_clip_norm,
                    )
                optimizer.step()
            run_loss += parts["loss/total"]
            for k, v in parts.items():
                if not k.startswith("loss/") or k == "loss/total":
                    continue
                run_parts[k] = run_parts.get(k, 0.0) + float(v)
            n_batches += 1
            if args.log_every_batches > 0 and batch_idx % args.log_every_batches == 0:
                elapsed_min = (time.time() - epoch_start) / 60.0
                print(
                    f"  epoch {epoch + 1}/{args.epochs} batch "
                    f"{batch_idx}/{len(train_loader)} elapsed={elapsed_min:.1f}m",
                    flush=True,
                )

        train_loss = run_loss / max(n_batches, 1)
        train_parts_avg = {k: v / max(n_batches, 1) for k, v in run_parts.items()}

        val_loss, val_map, _, _ = _evaluate(
            model, val_loader, compute_loss, decode_train, device, input_length, num_classes,
        )
        val_map30 = val_map["mAP@0.3"]
        val_map50 = val_map["mAP@0.5"]
        val_map70 = val_map["mAP@0.7"]
        val_map_mean = val_map["mAP_mean"]

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        log_dict = {
            "epoch": epoch,
            "train/loss": train_loss,
            "val/loss": val_loss,
            "val/mAP@0.3": val_map30,
            "val/mAP@0.5": val_map50,
            "val/mAP@0.7": val_map70,
            "val/mAP_mean": val_map_mean,
            "val/accuracy": val_map50,  # alias for cross-task dashboards
            "epoch_time_sec": epoch_time,
            "learning_rate": current_lr,
        }
        # Map e.g. "loss/cls" -> "train/loss_cls" to honour the metric naming convention.
        for k, v in train_parts_avg.items():
            log_dict[f"train/loss_{k.split('/', 1)[1]}"] = v
        run.log(log_dict)
        history.append(dict(log_dict))

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_map50)
            else:
                scheduler.step()

        if val_map50 > best_val_acc:
            best_val_acc = val_map50
            best_epoch = epoch
            epochs_without_improvement = 0
            run.summary["best_val_accuracy"] = best_val_acc
            run.summary["best_epoch"] = best_epoch
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == args.epochs - 1:
            parts_str = " ".join(
                f"{k.split('/', 1)[1]}={v:.3f}" for k, v in train_parts_avg.items()
            )
            print(
                f"  Epoch {epoch + 1:3d}/{args.epochs} | "
                f"train={train_loss:.4f} ({parts_str}) | "
                f"val_loss={val_loss:.4f} | val_mAP@0.5={val_map50:.3f} | "
                f"lr={current_lr:.2e} | {epoch_time:.1f}s"
            )

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            run.summary["early_stopped_epoch"] = epoch
            break

    total_time = time.time() - total_start
    run.summary["total_training_time_sec"] = total_time
    run.summary["final_val_accuracy"] = val_map50
    run.summary["final_val_loss"] = val_loss

    print("-" * 60)
    print(f"  Best val mAP@0.5: {best_val_acc:.4f} (epoch {best_epoch + 1})")
    print(f"  Total training time: {total_time:.1f}s")

    # ── Post-test on best checkpoint ──
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"\n  Loaded best checkpoint from {ckpt_path}")

    development_report = None
    development_predictions_path = None
    if development_report_loader is not None:
        selection_preds, selection_gts = _predictions_and_gts(
            model,
            val_loader,
            device,
            input_length,
            decode_permissive,
        )
        operating_threshold, selection_prf = pick_best_f1_threshold(
            selection_preds,
            selection_gts,
            num_classes=num_classes,
            iou_thresh=0.5,
        )
        report_preds, report_gts = _predictions_and_gts(
            model,
            development_report_loader,
            device,
            input_length,
            decode_permissive,
        )
        if join_guard_geometry is None:
            raise RuntimeError(
                "development report requires --join-guard-objectness yaml"
            )
        development_report = {
            "split": development_split,
            "selection_operating_threshold": operating_threshold,
            "selection_prf_at_threshold": selection_prf,
            **guard_aware_development_metrics(
                report_preds,
                report_gts,
                geometry=join_guard_geometry,
                num_classes=num_classes,
                operating_threshold=operating_threshold,
            ),
        }
        prediction_dir = output_dir / "predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        development_predictions_path = (
            prediction_dir / f"{run_tag}-development-report.json"
        )
        with development_predictions_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema_version": 1,
                    "run_tag": run_tag,
                    "dataset": args.dataset_id or args.data_dir,
                    "sample_ids": subset_sample_ids(development_report_set),
                    "operating_threshold": operating_threshold,
                    "join_guard_geometry": join_guard_geometry.to_dict(),
                    "predictions_at_score_ge_0.01": report_preds,
                    "ground_truths": report_gts,
                },
                handle,
                indent=2,
            )
            handle.write("\n")
        raw_map = development_report["raw"]["map"]
        non_guard_map = development_report["non_guard"]["map"]
        guard = development_report["guard"]
        alarm = development_report["shortcut_alarm"]
        print(
            "  development report: "
            f"raw mAP@0.5={raw_map['mAP@0.5']:.3f} "
            f"non-guard mAP@0.5={non_guard_map['mAP@0.5']:.3f} "
            f"guard predictions/join={guard['predictions_per_join']:.4f} "
            f"shortcut_alarm={alarm['triggered']}"
        )
        run.summary["development_report/raw_mAP@0.5"] = raw_map["mAP@0.5"]
        run.summary["development_report/non_guard_mAP@0.5"] = non_guard_map["mAP@0.5"]
        run.summary["development_report/guard_predictions_per_join"] = guard[
            "predictions_per_join"
        ]
        run.summary["development_report/guard_fraction_of_fp"] = guard[
            "fraction_of_raw_false_positives"
        ]
        run.summary["development_report/shortcut_alarm"] = int(alarm["triggered"])

    test_map = None
    ext = None
    per_class = None
    if args.defer_test:
        print("  Held-out test evaluation deferred by --defer-test")
        run.summary["test/status"] = "deferred"
    else:
        _, test_map, test_preds, test_gts = _evaluate(
            model, test_loader, compute_loss, decode_train, device, input_length, num_classes,
        )
        # Re-run val at a permissive decoding threshold so the F1-optimal
        # sweep has the full PR curve to work with.
        val_preds_full, val_gts_full = _predictions_and_gts(
            model, val_loader, device, input_length, decode_permissive,
        )
        ext = _extended_test_metrics(
            val_preds_full, val_gts_full, test_preds, test_gts, input_length, num_classes,
            collar_mode=args.collar_mode,
        )
        print(
            f"  test mAP@0.3={test_map['mAP@0.3']:.3f}  "
            f"mAP@0.5={test_map['mAP@0.5']:.3f}  "
            f"mAP@0.7={test_map['mAP@0.7']:.3f}  "
            f"mAP_mean={test_map['mAP_mean']:.3f}"
        )
        print(
            f"  COCO: mAP@0.75={ext['coco']['mAP@0.75']:.3f}  "
            f"mAP@[0.5:0.95]={ext['coco']['mAP@[0.5:0.95]']:.3f}"
        )
        print(
            f"  F1-optimal threshold (val)={ext['f1_operating_threshold_val']:.2f}  "
            f"macro-F1(test)={ext['prf_test_at_best']['macro']['f1']:.3f}  "
            f"micro-F1(test)={ext['prf_test_at_best']['micro']['f1']:.3f}"
        )
        print(
            f"  collar F1: tight={ext['collar_f1']['tight']['macro']['f1']:.3f}  "
            f"loose={ext['collar_f1']['loose']['macro']['f1']:.3f}"
        )
        print(f"  TIDE: {ext['tide']['counts']}")
        print(
            f"  TIDE DeltaAP: cls={ext['tide_dap']['DeltaAP_cls']:+.3f}  "
            f"loc={ext['tide_dap']['DeltaAP_loc']:+.3f}  "
            f"dup={ext['tide_dap']['DeltaAP_dup']:+.3f}  "
            f"bg={ext['tide_dap']['DeltaAP_bg']:+.3f}  "
            f"fn={ext['tide_dap']['DeltaAP_fn']:+.3f}"
        )

        run.summary["test/mAP@0.3"] = test_map["mAP@0.3"]
        run.summary["test/mAP@0.5"] = test_map["mAP@0.5"]
        run.summary["test/mAP@0.7"] = test_map["mAP@0.7"]
        run.summary["test/mAP@0.75"] = ext["coco"]["mAP@0.75"]
        run.summary["test/mAP@[0.5:0.95]"] = ext["coco"]["mAP@[0.5:0.95]"]
        run.summary["test/mAP_mean"] = test_map["mAP_mean"]
        run.summary["test/accuracy"] = test_map["mAP@0.5"]  # cross-task alias
        # Operating-point P/R/F1
        run.summary["test/f1_operating_threshold"] = ext["f1_operating_threshold_val"]
        run.summary["test/macro_f1"] = ext["prf_test_at_best"]["macro"]["f1"]
        run.summary["test/micro_f1"] = ext["prf_test_at_best"]["micro"]["f1"]
        run.summary["test/macro_precision"] = ext["prf_test_at_best"]["macro"]["precision"]
        run.summary["test/macro_recall"] = ext["prf_test_at_best"]["macro"]["recall"]
        # Collar F1
        run.summary["test/collar_f1_tight"] = ext["collar_f1"]["tight"]["macro"]["f1"]
        run.summary["test/collar_f1_loose"] = ext["collar_f1"]["loose"]["macro"]["f1"]
        # TIDE
        for err_type, count in ext["tide"]["counts"].items():
            run.summary[f"test/tide_count_{err_type}"] = count
        for err_type in ("cls", "loc", "dup", "bg", "fn"):
            run.summary[f"test/tide_DeltaAP_{err_type}"] = ext["tide_dap"][f"DeltaAP_{err_type}"]
        run.summary["test/tide_mAP_all_fixed"] = ext["tide_dap"]["mAP_all_fixed"]

        # Per-class AP table
        per_class = test_map.get("per_class_AP@0.5", [])
        rows = []
        for cid, ap in enumerate(per_class):
            name = class_names[cid] if cid < len(class_names) else f"class_{cid}"
            rows.append([name, None if ap != ap else round(float(ap), 4)])  # NaN -> None
        if not args.no_wandb:
            run.log({"test/per_class_AP": wandb.Table(columns=["Class", "AP@0.5"], data=rows)})

    # ── Efficiency metrics ──
    # Latency is measured on CPU (single-thread, batch=1) — closest proxy
    # for the embedded deployment target. GPU latency at batch=1 is dominated
    # by the kernel-launch floor and does not discriminate between models.
    model_cpu = copy.deepcopy(model).cpu()
    model_cpu.train(False)
    latency = measure_inference_latency(
        model_cpu, (1, 1, input_length), torch.device("cpu"),
        warmup=max(0, int(args.latency_warmup)),
        n_runs=max(1, int(args.latency_runs)),
    )
    del model_cpu
    peak_ram = measure_peak_ram(model, (1, 1, input_length), device)
    _, size_mb = measure_model_size(model)

    run.summary["inference_latency_median_ms"] = latency["median_ms"]
    run.summary["inference_latency_p95_ms"] = latency["p95_ms"]
    run.summary["latency_device"] = "cpu"
    run.summary["peak_ram_mb"] = peak_ram
    run.summary["model_size_mb"] = size_mb

    print(
        f"  latency (cpu): median={latency['median_ms']:.3f} ms  "
        f"p95={latency['p95_ms']:.3f} ms  |  "
        f"peak_ram={peak_ram:.1f} MB  |  size={size_mb:.2f} MB"
    )

    # ── JSON result for offline aggregation ──
    result = {
        "run_tag": run_tag,
        "backbone": result_backbone,
        "backbone_factory": args.backbone,
        "head": args.head,
        "dataset": args.dataset_id or args.data_dir,
        "dataset_path": args.data_dir,
        "dataset_registry": dataset_registry,
        "data_audit": {
            "status": data_audit_report["status"],
            "dataset_kind": data_audit_report["dataset_kind"],
            "issues": data_audit_report["issues"],
            "preprocessing": data_audit_report.get("preprocessing"),
        },
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "development_report_samples": (
            len(development_report_set)
            if development_report_set is not None
            else None
        ),
        "test_samples": len(test_set) if test_set is not None else None,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": args.scheduler,
        "amp": bool(args.amp),
        "param_budget": args.param_budget,
        "param_budget_achieved": budget_info["params"] if budget_info else None,
        "seed": args.seed,
        "params": num_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "frozen_params": frozen_params,
        "moment_official_mode": (
            args.moment_official_mode if args.backbone == "moment_official" else None
        ),
        "macs": model_macs,
        "size_mb": round(size_mb, 3),
        "peak_ram_mb": round(peak_ram, 3),
        "latency_median_ms": round(latency["median_ms"], 4),
        "latency_p95_ms": round(latency["p95_ms"], 4),
        "latency_device": "cpu",
        "input_length": int(input_length),
        "decim_factor": int(args.decim_factor),
        "decim_segment_length": (
            int(decim_segment_length) if decim_segment_length is not None else None
        ),
        "native_length": int(args.native_length),
        "num_classes": int(num_classes),
        "class_names": class_names,
        "hardware": hardware,
        "class_weights_mode": args.class_weights,
        "class_weights": class_weights_json,
        "best_val_accuracy": round(best_val_acc, 4),
        "best_epoch": best_epoch,
        "final_val_accuracy": round(val_map50, 4),
        "final_val_loss": round(val_loss, 4),
        "total_training_time_sec": round(total_time, 2),
        "test_status": "deferred" if args.defer_test else "complete",
        "development_group_split": args.development_group_split,
        "development_split": development_split,
        "join_guard_objectness": args.join_guard_objectness,
        "join_guard_geometry": (
            join_guard_geometry.to_dict() if join_guard_geometry is not None else None
        ),
        "ignored_objectness_cells": (
            int((~objectness_valid_mask).sum().item())
            if objectness_valid_mask is not None
            else 0
        ),
        "history": history,
        "development_report": development_report,
        "development_predictions": (
            str(development_predictions_path)
            if development_predictions_path is not None
            else None
        ),
        "checkpoint": str(ckpt_path),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    if not args.defer_test:
        result.update(
            {
                "test_mAP@0.3": round(test_map["mAP@0.3"], 4),
                "test_mAP@0.5": round(test_map["mAP@0.5"], 4),
                "test_mAP@0.7": round(test_map["mAP@0.7"], 4),
                "test_mAP_mean": round(test_map["mAP_mean"], 4),
                "test_mAP@0.75": round(ext["coco"]["mAP@0.75"], 4),
                "test_mAP@[0.5:0.95]": round(ext["coco"]["mAP@[0.5:0.95]"], 4),
                "test_mAP_per_iou": {
                    str(k): round(v, 4) for k, v in ext["coco"]["mAP_per_iou"].items()
                },
                "per_class_AP@0.5": [
                    None if ap != ap else round(float(ap), 4) for ap in per_class
                ],
                "test_f1_operating_threshold": round(ext["f1_operating_threshold_val"], 3),
                "test_macro_f1": round(ext["prf_test_at_best"]["macro"]["f1"], 4),
                "test_micro_f1": round(ext["prf_test_at_best"]["micro"]["f1"], 4),
                "test_per_class_prf": [
                    {k: round(pc[k], 4) if isinstance(pc[k], float) else pc[k] for k in pc}
                    for pc in ext["prf_test_at_best"]["per_class"]
                ],
                "test_collar_f1": {
                    "tight": {
                        "collar": ext["collar_f1"]["tight"]["collar"],
                        "macro_f1": round(ext["collar_f1"]["tight"]["macro"]["f1"], 4),
                        "micro_f1": round(ext["collar_f1"]["tight"]["micro"]["f1"], 4),
                    },
                    "loose": {
                        "collar": ext["collar_f1"]["loose"]["collar"],
                        "macro_f1": round(ext["collar_f1"]["loose"]["macro"]["f1"], 4),
                        "micro_f1": round(ext["collar_f1"]["loose"]["micro"]["f1"], 4),
                    },
                },
                "test_tide": ext["tide"],
                "test_tide_dap": {k: round(v, 4) for k, v in ext["tide_dap"].items()},
                "test_scale_metrics": ext["scale"],
                "test_pr_curves": ext["pr_curves"],
                "test_confusion_at_f1": ext["confusion"],
            }
        )
    if pretrained_metadata is not None:
        result["pretrained_metadata"] = pretrained_metadata
    json_path = runs_dir / f"{run_tag}.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Result saved to {json_path}")

    if not args.no_wandb:
        run.finish()


if __name__ == "__main__":
    main()
