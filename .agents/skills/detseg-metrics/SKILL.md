---
name: detseg-metrics
description: Use for P1 W&B metric names, train/val/test summaries, extended detection diagnostics, cross-task aliases, config schema, efficiency/deployment metrics, OOD metric keys, and leaderboard ranking.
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
- `train/no_object_weight` and head-specific loss keys when emitted by FCOS/DETR should stay under the `train/` namespace.

Validation/test:

- `val/mAP@0.3`, `val/mAP@0.5`, `val/mAP@0.7`, `val/mAP_mean`
- `test/mAP@0.3`, `test/mAP@0.5`, `test/mAP@0.7`, `test/mAP_mean`
- `test/accuracy` as alias for `test/mAP@0.5`
- `test/per_class_AP`
- Extended JSON-only or summary keys may include `test_coco`, `test_f1_operating_threshold_val`, `test_prf_val_at_best`, `test_prf_at_best`, `test_collar_f1`, `test_tide`, `test_tide_dap`, `test_scale`, `test_pr_curves`, and `test_confusion_at_f1`.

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
- `num_classes`, `class_names`, `input_length`, `task`, `seed`, and `dataset` should be present for reconstruction and plotting.

## Efficiency Metrics

- `inference_latency_median_ms`
- `inference_latency_p95_ms`
- `latency_device`, conventionally `cpu`
- `peak_ram_mb`
- `model_size_mb`
- `model_macs`
- Aggregation aliases commonly use `latency_median_ms`, `size_mb`, `params`, and `macs`.

## Deployment/Postprocess Metrics

`detseg.postprocess` enriches finished JSONs with:

- `embed/latency_median_ms_cpu`
- `embed/latency_median_ms_cuda`
- `embed/latency_median_ms_onnx_cpu`
- `latency_scaling` as `{input_length: median_ms}`
- `embed/size_fp32_mb`
- `embed/size_int8_mb`
- `embed/size_ratio`
- `embed/DeltaAP_quant@0.5` when quantized mAP degradation is requested

## Config Schema

Required config keys:

- `model_name`, `model_size_params`, `model_macs`
- `dataset`, `dataset_size`
- `epochs`, `batch_size`, `learning_rate`, `optimizer`
- `seed`, `patience`
- `task`, `input_length`, `num_classes`
- `scheduler`, `weight_decay`

Detection config adds backbone/head, detector thresholds, decoder thresholds, `final_stride` where relevant, FCOS/DETR loss weights, `num_queries`, AMP/grad-clip settings, pretraining metadata, decimation settings, and parameter-budget fields when relevant. Segmentation config adds Dice/T-MSE weights, architecture depth/width when relevant, `macs_mode`, `min_interval_length`, and parameter-budget fields when relevant.

## Data-Audit Metadata

- Preflight results should remain inspectable in logs or JSON when added.
- Decimation runs should record `decim_factor`, `native_length`, and `decim_segment_length`/inferred segment length.
- Long-sequence or dataset-audit metrics should not be flattened into train/val/test metric namespaces unless they are part of a deliberate reporting schema.

## Ranking

- Unified leaderboard ranking key is `test/mAP@0.5`.
- Preserve the task-native metric under a separate primary metric field when aggregating.
- Per-task leaderboards sort detection by `test_mAP@0.5` and segmentation by `test_mIoU`; cross-task aggregation uses `test_mAP@0.5`.
