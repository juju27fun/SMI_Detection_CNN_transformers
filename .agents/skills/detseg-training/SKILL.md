---
name: detseg-training
description: Use for P1 detection and segmentation training scripts, heads/losses, model construction, checkpointing, post-test evaluation, preflight data gates, efficiency profiling, postprocess-compatible JSON export, and checkpoint reconstruction.
---

# Detseg Training

Use this skill when editing `detseg/train_detection.py`, `detseg/train_segmentation.py`, losses, model factories, checkpointing, `detseg/training_common.py`, `detseg/preflight_data_gate.py`, or code that must rebuild trained models from run JSONs.

## Detection

- Entry point: `python -m detseg.train_detection`.
- Model construction: `build_detector(backbone, num_classes=..., head=..., ...)`.
- Supported heads: `yolo`, `fcos`, `detr`.
- Common backbones: `fcn1d`, `resnet1d`, `inception1d`, `tcn1d`, `conv1d_gap`, `convnext1d`, `swin1d`, `patchtst`, `patchtst_pretrained`.
- Losses: `Yolo1DLoss`, `FCOS1DLoss`, `DETR1DLoss`.
- YOLO components: objectness, classification, box regression.
- FCOS components: classification, bbox/IoU regression, centerness; FPN is enabled by default and can be disabled with `--no-fcos-fpn`.
- DETR components: classification, L1, 1D-IoU/GIoU-style matching loss, no-object class weight, Hungarian matching, `--num-queries`.
- Validation metric: `val/accuracy = val/mAP@0.5`.
- Predictions are decoded with the head-specific decoder: `decode_predictions()`, `decode_fcos_predictions()`, or `decode_detr_predictions()`, then scored with `compute_map1d()`.
- Extended test metrics include COCO-style mAP, PR/F1 at a validation-selected threshold, collar F1, TIDE/DeltaAP, scale breakdowns, per-class PR curves, and confusion matrices.
- Detection supports `--param-budget`, `--amp`, `--amp-dtype`, `--grad-clip-norm`, per-family LR (`--lr-cnn`, `--lr-transformer`), LR warmup, P0 classifier warm-start, PatchTST pretrained modes, and adaptive decimation.

## Segmentation

- Entry point: `python -m detseg.train_segmentation`.
- Model construction: `build_segmenter(model, num_classes=4, ...)`.
- Matched-capacity construction: `scale_segmenter_to_budget(model, target_params=...)`.
- Supported models: `phasenet`, `ecg_delnet`, `ed_tcn`, `ms_tcn`, `patchtst`, `swin1d`/`swin`.
- Loss: `SegLoss` with cross-entropy, Dice, and optional T-MSE.
- Validation metric: `val/accuracy = val/mIoU`.
- Cross-task mAP is computed by converting masks to intervals with `mask_to_intervals()`.
- Segmentation supports `--param-budget`, per-family LR, LR warmup, `--macs-mode auto|off`, `--skip-macs`, and `--min-interval-length`.

## Data Gate

- Training entry points run `enforce_pretraining_gate()` by default in warning mode.
- Use `--data-audit off|warn|strict` and `--data-audit-max-long-samples` to control the preflight.
- Detection decimation must forward `--decim-factor`, `--native-length`, and, for long sequences, `--decim-segment-length` or an inferable `signal_lengths.source_segment`.
- Strict preflight should fail before expensive training when structural, label, or long-sequence integrity checks fail.

## Checkpoints And JSON

- Save the best checkpoint when validation accuracy improves and reload it before final test evaluation.
- Write a complete result dict to `<output_dir>/runs/<run_tag>.json`.
- The JSON must include `input_length` so `detseg/plotting.py` can build accuracy-vs-length figures.
- Detection run tags include the head: `<backbone>-<head>-seed<seed>-<run_id>`.
- Segmentation run tags use `<model>-segmentation-seed<seed>-<run_id>`.
- JSONs must retain reconstruction fields used by `detseg.postprocess` and OOD: `task`, `backbone`/`model`, `head`, `num_classes`, `input_length`, `final_stride` where applicable, parameter-budget fields, and PatchTST pretrained metadata when applicable.

## Efficiency Profiling

- Import profiling helpers from the installed `p0.training_utils` package.
- Preserve helpers for MACs, inference latency, peak RAM, and model size.
- Canonical latency is CPU, single-thread, batch size 1, with warmup and repeated runs.
- Log median and p95 latency when available.
- Transformer segmenters on long inputs may skip MACs in `auto` mode; use `--macs-mode off` for smoke runs.
- Post-training enrichment lives in `detseg.postprocess` and depends on faithful model reconstruction from JSON + checkpoint.

## Validation

- For detection changes, run `python -m detseg.tests.smoke_train` or a tiny `train_detection` command.
- For segmentation changes, run `python -m detseg.tests.smoke_seg` or a tiny `train_segmentation` command.
- For shared changes, validate both task families.
- For model reconstruction, postprocess, quantization, or export changes, run the narrowest relevant test such as `python -m pytest detseg/tests/test_postprocess_onnx_cpu.py` or a single `python -m detseg.postprocess --pattern ...`.
