---
name: detseg-metrics
description: Use for P1 W&B metric names, train/val/test summaries, cross-task aliases, config schema, efficiency metrics, OOD metric keys, and leaderboard ranking.
---

# Detseg Metrics

Use this skill when changing metric logging, aggregation schemas, or plot inputs.

## Per-Epoch Shared Keys

- `epoch`
- `train/loss`
- `val/loss`
- `val/accuracy`
- `epoch_time_sec`
- `learning_rate`

## Detection Metrics

Training:

- `train/loss_obj`
- `train/loss_cls`
- `train/loss_box`
- `train/loss_bbox`
- `train/loss_ctr`
- `train/loss_l1`
- `train/loss_giou`

Validation/test:

- `val/mAP@0.3`, `val/mAP@0.5`, `val/mAP@0.7`, `val/mAP_mean`
- `test/mAP@0.3`, `test/mAP@0.5`, `test/mAP@0.7`, `test/mAP_mean`
- `test/accuracy` as alias for `test/mAP@0.5`
- `test/per_class_AP`

## Segmentation Metrics

Training:

- `train/loss_ce`
- `train/loss_dice`
- `train/loss_tmse`

Validation/test:

- `val/mIoU`, `val/dice_mean`, `val/pixel_acc`, `val/boundary_f1`
- `test/mIoU`, `test/dice_mean`, `test/pixel_acc`, `test/boundary_f1`
- `test/accuracy` as alias for `test/mIoU`
- cross-task `test/mAP@0.3`, `test/mAP@0.5`, `test/mAP@0.7`, `test/mAP_mean`
- `test/per_class_IoU`

## Summary Metrics

- `best_val_accuracy`
- `best_epoch`
- `total_training_time_sec`
- `final_val_accuracy`
- `final_val_loss`
- `model_size_params`
- `model_macs`
- `dataset_size`
- `early_stopped_epoch` when early stopping triggers

## Efficiency Metrics

- `inference_latency_median_ms`
- `inference_latency_p95_ms`
- `latency_device`, conventionally `cpu`
- `peak_ram_mb`
- `model_size_mb`
- `model_macs`

## Config Schema

Required config keys:

- `model_name`, `model_size_params`, `model_macs`
- `dataset`, `dataset_size`
- `epochs`, `batch_size`, `learning_rate`, `optimizer`
- `seed`, `patience`
- `task`, `input_length`, `num_classes`
- `scheduler`, `weight_decay`

Detection config adds backbone/head, detector thresholds, and parameter-budget fields when relevant. Segmentation config adds Dice/T-MSE weights, architecture depth/width when relevant, `macs_mode`, and parameter-budget fields when relevant.

## Ranking

- Unified leaderboard ranking key is `test/mAP@0.5`.
- Preserve the task-native metric under a separate primary metric field when aggregating.
