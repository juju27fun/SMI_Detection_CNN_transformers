---
name: detseg-training
description: Use for P1 detection and segmentation training scripts, losses, model construction, checkpointing, post-test evaluation, efficiency profiling, and run JSON export.
---

# Detseg Training

Use this skill when editing `detseg/train_detection.py`, `detseg/train_segmentation.py`, losses, model factories, checkpointing, or shared training utilities.

## Detection

- Entry point: `python -m detseg.train_detection`.
- Model construction: `build_detector(backbone, num_classes=3, ...)`.
- Loss: `Yolo1DLoss`.
- Loss components: objectness, classification, box regression, plus FCOS/DETR components when those heads are active.
- Validation metric: `val/accuracy = val/mAP@0.5`.
- Predictions are decoded with `decode_predictions()` and scored with `compute_map1d()`.

## Segmentation

- Entry point: `python -m detseg.train_segmentation`.
- Model construction: `build_segmenter(model, num_classes=4, ...)`.
- Matched-capacity construction: `scale_segmenter_to_budget(model, target_params=...)`.
- Loss: `SegLoss` with cross-entropy, Dice, and optional T-MSE.
- Validation metric: `val/accuracy = val/mIoU`.
- Cross-task mAP is computed by converting masks to intervals with `mask_to_intervals()`.

## Checkpoints And JSON

- Save the best checkpoint when validation accuracy improves.
- Reload the best checkpoint before final test evaluation.
- Write a complete result dict to `<output_dir>/runs/<run_tag>.json`.
- The JSON must include `input_length` so `detseg/plotting.py` can build accuracy-vs-length figures.

## Efficiency Profiling

- P1 imports profiling helpers from `../P0/training_utils.py`.
- Preserve helpers for MACs, inference latency, peak RAM, and model size.
- Canonical latency is CPU, single-thread, batch size 1, with warmup and repeated runs.
- Log median and p95 latency when available.
- Transformer segmenters on long inputs may skip MACs in `auto` mode; use `--macs-mode off` for smoke runs.

## Validation

- For detection changes, run `python -m detseg.tests.smoke_train` or a tiny `train_detection` command.
- For segmentation changes, run `python -m detseg.tests.smoke_seg` or a tiny `train_segmentation` command.
- For shared changes, validate both task families.
