"""Dense 1D segmentation training entry point.

Trains one segmenter from the zoo (PhaseNet, ECG-DelNet, ED-TCN, MS-TCN++,
PatchTST, or Swin-1D)
on `datasets/processed/yolo-v3/v1/` via the `SegmentationDataset` wrapper. Logs per-epoch
metrics, saves the best checkpoint by `val/mIoU`, and runs a post-test
pass that reports both dense-segmentation metrics (mIoU, Dice, pixel
accuracy, boundary F1) AND the cross-task unified mAP obtained by
converting predicted masks to intervals.

W&B metric names follow `AGENTS.md` and `.agents/skills/detseg-metrics/SKILL.md`:
  - Per-epoch: epoch, train/loss, val/loss, val/mIoU, val/accuracy (=mIoU),
               epoch_time_sec, learning_rate
  - Summary:   best_val_accuracy (=best val/mIoU), best_epoch,
               total_training_time_sec, final_val_accuracy, final_val_loss,
               model_size_params, dataset_size
  - Test pfx:  test/mIoU, test/dice_mean, test/pixel_acc, test/boundary_f1,
               test/accuracy (=mIoU), test/mAP@{0.3,0.5,0.7}, test/mAP_mean
  - Efficiency: inference_latency_median_ms, peak_ram_mb, model_size_mb,
                model_macs

By convention `val/accuracy = val/mIoU` and `test/accuracy = test/mIoU`
so a single dashboard works across detection and segmentation runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import time
from datetime import datetime

import numpy as np
import torch
import wandb
from torch.utils.data import DataLoader

from detseg.data import SegmentationDataset
from detseg.preflight_data_gate import enforce_pretraining_gate
from detseg.losses import SegLoss
from detseg.metrics import compute_map1d, compute_seg_metrics, mask_to_intervals
from detseg.models import build_segmenter, scale_segmenter_to_budget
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

_PROFILERS = load_p0_profilers()
compute_model_macs = _PROFILERS["compute_model_macs"]
measure_inference_latency = _PROFILERS["measure_inference_latency"]
measure_model_size = _PROFILERS["measure_model_size"]
measure_peak_ram = _PROFILERS["measure_peak_ram"]

CLASS_NAMES = ["background", "2um", "4um", "10um"]
NUM_CLASSES = 4
NUM_PARTICLE_CLASSES = 3  # for cross-task mAP (bg is dropped)


# ───────────────────────────────────────────────────────────────────
# Evaluation helper
# ───────────────────────────────────────────────────────────────────
def _evaluate(model, loader, loss_fn, device):
    """Compute val loss + seg metrics in a single pass over the loader.

    Returns `(val_loss, metrics_dict, pred_masks, gt_masks)` where
    `pred_masks` / `gt_masks` are numpy arrays of shape `(N, L)`.
    """
    model.train(False)
    total_loss = 0.0
    n_batches = 0
    pred_chunks, gt_chunks = [], []
    with torch.no_grad():
        for signals, masks in loader:
            signals = signals.to(device)
            masks_gpu = masks.to(device)
            logits = model(signals)
            loss, _ = loss_fn(logits, masks_gpu)
            total_loss += float(loss.item())
            n_batches += 1

            # Argmax for metrics. MS-TCN++ returns a list in training mode only;
            # in eval mode it already returns the last-stage tensor.
            if isinstance(logits, list):
                logits = logits[-1]
            pred_chunks.append(torch.argmax(logits, dim=1).cpu().numpy())
            gt_chunks.append(masks.numpy())

    val_loss = total_loss / max(n_batches, 1)
    if pred_chunks:
        pred_masks = np.concatenate(pred_chunks, axis=0)
        gt_masks = np.concatenate(gt_chunks, axis=0)
    else:
        pred_masks = np.zeros((0, 0), dtype=np.int64)
        gt_masks = np.zeros((0, 0), dtype=np.int64)
    metrics = compute_seg_metrics(pred_masks, gt_masks, num_classes=NUM_CLASSES)
    return val_loss, metrics, pred_masks, gt_masks


# ───────────────────────────────────────────────────────────────────
# Argument parsing
# ───────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="1D segmentation training.")
    # Model
    p.add_argument("--model", type=str, default="phasenet",
                   choices=[
                       "phasenet", "ecg_delnet", "ed_tcn", "ms_tcn",
                       "patchtst", "swin1d", "swin",
                   ])
    p.add_argument("--seg-depth", type=int, default=4,
                   help="ECG-DelNet encoder depth (2-5).")
    p.add_argument("--seg-width", type=int, default=16,
                   help="ECG-DelNet base width (doubled per stage).")
    p.add_argument("--param-budget", type=int, default=None,
                   help="Target trainable-parameter count. When set, scalable "
                        "segmenters are resized for matched-capacity comparisons.")
    p.add_argument("--param-budget-tolerance", type=float, default=0.2,
                   help="Acceptable relative deviation around --param-budget.")
    # Data
    p.add_argument("--data-dir", type=str, default="datasets/processed/yolo-v3/v1")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--data-audit", choices=["off", "warn", "strict"], default="warn",
                   help="Run the non-destructive pre-training data gate. "
                        "Default warn surfaces issues; strict fails before training.")
    p.add_argument("--data-audit-max-long-samples", type=int, default=64,
                   help="Maximum long-sequence samples per split audited by the "
                        "training preflight gate. Use 0 for a full long audit.")
    # Training
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-cnn", type=float, default=None,
                   help="Per-family LR for CNN/decoder parameters. Defaults to --lr.")
    p.add_argument("--lr-transformer", type=float, default=None,
                   help="Per-family LR for transformer parameters. Defaults to --lr / 20.")
    p.add_argument("--lr-warmup-epochs", type=int, default=0,
                   help="Linear warmup over the first N epochs before cosine.")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adamw")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--scheduler", choices=["none", "cosine", "plateau"], default="cosine")
    p.add_argument("--patience", type=int, default=0,
                   help="Early stopping patience (0 = disabled).")
    # Loss
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--tmse-weight", type=float, default=0.15,
                   help="T-MSE weight (MS-TCN++ only).")
    p.add_argument("--tmse-threshold", type=float, default=4.0)
    p.add_argument("--macs-mode", choices=["auto", "off"], default="auto",
                   help="Compute model MACs before training. Use off for very "
                        "slow transformer/long-sequence smoke runs.")
    p.add_argument("--skip-macs", action="store_true",
                   help="Alias for --macs-mode off.")
    # Post-processing (mask → intervals) for cross-task mAP
    p.add_argument("--min-interval-length", type=int, default=50,
                   help="Drop mask runs shorter than this many samples.")
    # Bookkeeping
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", type=str, default="run1")
    p.add_argument("--output-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/segmentation/detseg_output_seg")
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


def _segmenter_kwargs_from_args(args) -> dict:
    kwargs = {}
    if args.model == "ecg_delnet":
        kwargs = {"depth": args.seg_depth, "base_width": args.seg_width}
    return kwargs


def _build_segmenter_from_args(args) -> tuple[torch.nn.Module, dict | None]:
    kwargs = _segmenter_kwargs_from_args(args)
    if args.param_budget is None:
        return build_segmenter(args.model, num_classes=NUM_CLASSES, **kwargs), None
    model, budget_info = scale_segmenter_to_budget(
        args.model,
        target_params=args.param_budget,
        tolerance=args.param_budget_tolerance,
        extra_kwargs={"num_classes": NUM_CLASSES, **kwargs},
    )
    return model, budget_info


# ───────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────
def main():
    global CLASS_NAMES, NUM_CLASSES, NUM_PARTICLE_CLASSES

    args = _build_parser().parse_args()
    particle_class_names = load_dataset_class_names(args.data_dir, CLASS_NAMES[1:])
    CLASS_NAMES = ["background", *particle_class_names]
    NUM_CLASSES = len(CLASS_NAMES)
    NUM_PARTICLE_CLASSES = len(particle_class_names)

    max_long_samples = (
        None if args.data_audit_max_long_samples == 0
        else args.data_audit_max_long_samples
    )
    enforce_pretraining_gate(
        data_dir=args.data_dir,
        mode=args.data_audit,
        max_long_samples_per_split=max_long_samples,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ──
    train_set = SegmentationDataset(
        f"{args.data_dir}/train", augment=True, aug_seed=args.seed,
    )
    val_set = SegmentationDataset(f"{args.data_dir}/val", augment=False)
    test_set = SegmentationDataset(f"{args.data_dir}/test", augment=False)
    print(f"train={len(train_set)}  val={len(val_set)}  test={len(test_set)}")
    print(f"classes={NUM_CLASSES}: {CLASS_NAMES}")

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    input_length = train_set[0][0].shape[-1]

    # ── Model ──
    model, budget_info = _build_segmenter_from_args(args)
    model = model.to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model: {args.model} segmenter | params={num_params:,}")
    if budget_info is not None:
        print(
            f"  param-budget: target={args.param_budget:,}  "
            f"achieved={budget_info['params']:,}  "
            f"knob={budget_info['knob_name']}={budget_info['knob_value']:.3g}  "
            f"converged={budget_info['converged']}"
        )

    # MACs (pre-training so cheap). MS-TCN returns a list in training mode, so
    # we temporarily flip to eval mode to get a single tensor for thop.
    auto_skip_macs = (
        args.macs_mode == "auto"
        and args.model in {"patchtst", "swin1d", "swin"}
        and input_length >= 8192
    )
    if args.skip_macs or args.macs_mode == "off" or auto_skip_macs:
        model_macs = None
        reason = "transformer long-sequence auto-skip" if auto_skip_macs else "--macs-mode off"
        print(f"  MACs: skipped ({reason})")
    else:
        was_training = model.training
        try:
            model.train(False)
            model_macs = compute_model_macs(model, (1, 1, input_length), device)
        except Exception as e:
            print(f"  MACs: skipped ({e})")
            model_macs = None
        finally:
            if was_training:
                model.train(True)

    # ── Loss / optim / sched ──
    loss_fn = SegLoss(
        num_classes=NUM_CLASSES,
        dice_weight=args.dice_weight,
        tmse_weight=args.tmse_weight,
        tmse_threshold=args.tmse_threshold,
    )
    optimizer = _create_optimizer(model, args)
    scheduler = _create_scheduler(optimizer, args)

    # ── W&B ──
    run_tag = f"{args.model}-segmentation-seed{args.seed}-{args.run_id}"
    config = {
        "model_name": args.model,
        "model_size_params": num_params,
        "model_macs": model_macs,
        "dataset": args.data_dir,
        "dataset_size": len(train_set),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "lr_cnn": args.lr_cnn,
        "lr_transformer": args.lr_transformer,
        "lr_warmup_epochs": args.lr_warmup_epochs,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "patience": args.patience,
        "task": "segmentation",
        "input_length": input_length,
        "num_classes": NUM_CLASSES,
        "scheduler": args.scheduler,
        "weight_decay": args.weight_decay,
        "dice_weight": args.dice_weight,
        "tmse_weight": args.tmse_weight,
        "tmse_threshold": args.tmse_threshold,
        "seg_depth": args.seg_depth,
        "seg_width": args.seg_width,
        "min_interval_length": args.min_interval_length,
        "param_budget": args.param_budget,
        "param_budget_tolerance": args.param_budget_tolerance,
        "macs_mode": "off" if args.skip_macs else args.macs_mode,
    }
    if budget_info is not None:
        config.update({
            "budget_params_actual": budget_info["params"],
            "budget_knob": budget_info["knob_name"],
            "budget_knob_value": budget_info["knob_value"],
            "budget_converged": budget_info["converged"],
        })

    if args.no_wandb:
        run = NullRun()
    else:
        mode = "offline" if args.wandb_offline else "online"
        run = wandb.init(
            project=WANDB_PROJECT,
            config=config,
            group=args.model,
            tags=["segmentation", f"seed{args.seed}"],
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
    run.summary["dataset_size"] = len(train_set)
    if model_macs is not None:
        run.summary["model_macs"] = model_macs

    # ── Training loop ──
    best_val_acc = 0.0   # val/accuracy = val/mIoU
    best_epoch = 0
    epochs_without_improvement = 0
    total_start = time.time()
    val_loss = float("nan")
    val_miou = 0.0

    ckpt_path = output_dir / f"{run_tag}_best.pth"

    print(f"\nTraining for {args.epochs} epochs...")
    print("-" * 60)

    for epoch in range(args.epochs):
        epoch_start = time.time()

        model.train()
        run_loss = 0.0
        run_ce = 0.0
        run_dice = 0.0
        run_tmse = 0.0
        n_batches = 0
        for signals, masks in train_loader:
            signals = signals.to(device)
            masks = masks.to(device)
            logits = model(signals)
            total, parts = loss_fn(logits, masks)
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            run_loss += parts["loss/total"]
            run_ce += parts["loss/ce"]
            run_dice += parts["loss/dice"]
            run_tmse += parts["loss/tmse"]
            n_batches += 1

        train_loss = run_loss / max(n_batches, 1)
        train_ce = run_ce / max(n_batches, 1)
        train_dice = run_dice / max(n_batches, 1)
        train_tmse = run_tmse / max(n_batches, 1)

        val_loss, val_metrics, _, _ = _evaluate(model, val_loader, loss_fn, device)
        val_miou = val_metrics["mIoU"]
        val_dice = val_metrics["dice_mean"]
        val_pixel_acc = val_metrics["pixel_acc"]
        val_bf1 = val_metrics["boundary_f1"]

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        run.log({
            "epoch": epoch,
            "train/loss": train_loss,
            "train/loss_ce": train_ce,
            "train/loss_dice": train_dice,
            "train/loss_tmse": train_tmse,
            "val/loss": val_loss,
            "val/mIoU": val_miou,
            "val/dice_mean": val_dice,
            "val/pixel_acc": val_pixel_acc,
            "val/boundary_f1": val_bf1,
            "val/accuracy": val_miou,  # alias for cross-task dashboards
            "epoch_time_sec": epoch_time,
            "learning_rate": current_lr,
        })

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_miou)
            else:
                scheduler.step()

        if val_miou > best_val_acc:
            best_val_acc = val_miou
            best_epoch = epoch
            epochs_without_improvement = 0
            run.summary["best_val_accuracy"] = best_val_acc
            run.summary["best_epoch"] = best_epoch
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == args.epochs - 1:
            print(
                f"  Epoch {epoch + 1:3d}/{args.epochs} | "
                f"train={train_loss:.4f} (ce={train_ce:.3f} dice={train_dice:.3f} tmse={train_tmse:.3f}) | "
                f"val_loss={val_loss:.4f} | val_mIoU={val_miou:.3f} | "
                f"lr={current_lr:.2e} | {epoch_time:.1f}s"
            )

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            run.summary["early_stopped_epoch"] = epoch
            break

    total_time = time.time() - total_start
    run.summary["total_training_time_sec"] = total_time
    run.summary["final_val_accuracy"] = val_miou
    run.summary["final_val_loss"] = val_loss

    print("-" * 60)
    print(f"  Best val mIoU: {best_val_acc:.4f} (epoch {best_epoch + 1})")
    print(f"  Total training time: {total_time:.1f}s")

    # ── Post-test on best checkpoint ──
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"\n  Loaded best checkpoint from {ckpt_path}")

    _, test_metrics, test_pred_masks, test_gt_masks = _evaluate(
        model, test_loader, loss_fn, device,
    )
    test_miou = test_metrics["mIoU"]
    test_dice = test_metrics["dice_mean"]
    test_pixel_acc = test_metrics["pixel_acc"]
    test_bf1 = test_metrics["boundary_f1"]
    print(
        f"  test mIoU={test_miou:.3f}  dice={test_dice:.3f}  "
        f"pixel_acc={test_pixel_acc:.3f}  boundary_f1={test_bf1:.3f}"
    )

    run.summary["test/mIoU"] = test_miou
    run.summary["test/dice_mean"] = test_dice
    run.summary["test/pixel_acc"] = test_pixel_acc
    run.summary["test/boundary_f1"] = test_bf1
    run.summary["test/accuracy"] = test_miou  # cross-task alias

    # Per-class IoU table.
    iou_per_class = test_metrics["iou_per_class"]
    rows = []
    for cid, iou in enumerate(iou_per_class):
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"class_{cid}"
        rows.append([name, None if iou != iou else round(float(iou), 4)])
    if not args.no_wandb:
        run.log({"test/per_class_IoU": wandb.Table(columns=["Class", "IoU"], data=rows)})

    # ── Unified mAP via mask→intervals (cross-task metric for Phase 4) ──
    preds_intervals = []
    for pm in test_pred_masks:
        ivs = mask_to_intervals(pm, min_length=args.min_interval_length)
        # compute_map1d expects (class_id, score, left, right) — use score=1.0.
        preds_intervals.append([(cid, 1.0, l, r) for (cid, l, r) in ivs])
    gts_intervals = []
    for gm in test_gt_masks:
        ivs = mask_to_intervals(gm, min_length=args.min_interval_length)
        gts_intervals.append([(cid, l, r) for (cid, l, r) in ivs])
    test_map = compute_map1d(
        preds_intervals, gts_intervals,
        num_classes=NUM_PARTICLE_CLASSES,
        iou_thresholds=(0.3, 0.5, 0.7),
    )
    print(
        f"  test mAP@0.3={test_map['mAP@0.3']:.3f}  "
        f"mAP@0.5={test_map['mAP@0.5']:.3f}  "
        f"mAP@0.7={test_map['mAP@0.7']:.3f}  "
        f"mAP_mean={test_map['mAP_mean']:.3f}"
    )
    run.summary["test/mAP@0.3"] = test_map["mAP@0.3"]
    run.summary["test/mAP@0.5"] = test_map["mAP@0.5"]
    run.summary["test/mAP@0.7"] = test_map["mAP@0.7"]
    run.summary["test/mAP_mean"] = test_map["mAP_mean"]

    # ── Efficiency metrics ──
    # Latency is measured on CPU (single-thread, batch=1) — closest proxy
    # for the embedded deployment target. GPU latency at batch=1 is dominated
    # by the kernel-launch floor and does not discriminate between models.
    model.train(False)
    model_cpu = copy.deepcopy(model).cpu()
    model_cpu.train(False)
    latency = measure_inference_latency(
        model_cpu, (1, 1, input_length), torch.device("cpu"),
        warmup=20, n_runs=200,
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
    per_class_iou_json = [
        None if iou != iou else round(float(iou), 4) for iou in iou_per_class
    ]
    result = {
        "run_tag": run_tag,
        "model": args.model,
        "task": "segmentation",
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "particle_class_names": particle_class_names,
        "seed": args.seed,
        "seg_depth": args.seg_depth,
        "seg_width": args.seg_width,
        "macs_mode": "off" if args.skip_macs else args.macs_mode,
        "params": num_params,
        "macs": model_macs,
        "param_budget": args.param_budget,
        "param_budget_tolerance": args.param_budget_tolerance,
        "budget_params_actual": None if budget_info is None else budget_info["params"],
        "budget_knob": None if budget_info is None else budget_info["knob_name"],
        "budget_knob_value": None if budget_info is None else budget_info["knob_value"],
        "budget_converged": None if budget_info is None else budget_info["converged"],
        "size_mb": round(size_mb, 3),
        "peak_ram_mb": round(peak_ram, 3),
        "latency_median_ms": round(latency["median_ms"], 4),
        "latency_p95_ms": round(latency["p95_ms"], 4),
        "latency_device": "cpu",
        "input_length": int(input_length),
        "best_val_accuracy": round(best_val_acc, 4),
        "best_epoch": best_epoch,
        "final_val_accuracy": round(val_miou, 4),
        "final_val_loss": round(val_loss, 4),
        "total_training_time_sec": round(total_time, 2),
        "test_mIoU": round(test_miou, 4),
        "test_dice_mean": round(test_dice, 4),
        "test_pixel_acc": round(test_pixel_acc, 4),
        "test_boundary_f1": round(test_bf1, 4),
        "test_mAP@0.3": round(test_map["mAP@0.3"], 4),
        "test_mAP@0.5": round(test_map["mAP@0.5"], 4),
        "test_mAP@0.7": round(test_map["mAP@0.7"], 4),
        "test_mAP_mean": round(test_map["mAP_mean"], 4),
        "per_class_IoU": per_class_iou_json,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    json_path = runs_dir / f"{run_tag}.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Result saved to {json_path}")

    if not args.no_wandb:
        run.finish()


if __name__ == "__main__":
    main()
