---
name: detseg-wandb
description: Use for P1 Weights & Biases setup, Detection_benchmark runs, canonical metrics and summaries, tables, postprocess results, and offline or disabled behavior.
---

# Detseg W&B

Use this skill when modifying W&B logging in P1.

## Project

- W&B project: `Detection_benchmark`.
- Group runs by `model_name`.
- Tags should include task, head/model family when useful, and seed.
- Detection run name convention: `{backbone}-{head}-seed{seed}-{run_id}`.
- Segmentation run name convention: `{model}-segmentation-seed{seed}-{run_id}`.
- `job_type` is usually `training`.

## Modes

- `--wandb-offline` should create offline runs.
- `--no-wandb` should use a no-op run object and still complete training/evaluation.
- Keep W&B optional for smoke tests and CI-like validation.
- OOD currently writes JSON outputs without requiring W&B.

## Metric Definitions

```python
run.define_metric("epoch")
run.define_metric("train/*", step_metric="epoch")
run.define_metric("val/*", step_metric="epoch")
run.define_metric("val/accuracy", summary="max", goal="maximize")
run.define_metric("val/loss", summary="min", goal="minimize")
```

`val/accuracy` is an alias: `val/mAP@0.5` for detection, `val/mIoU` for segmentation.

When adding deployment/postprocess metrics, keep `embed/*` keys as scalar summaries and avoid mixing them into per-epoch step metrics.

## Tables

- Detection logs `test/per_class_AP` with columns `Class`, `AP@0.5`.
- Segmentation logs `test/per_class_IoU` with columns `Class`, `IoU`.
- Extended detection artifacts may include PR curves, confusion matrices, TIDE summaries, and scale breakdowns; log these as tables or summary JSON rather than per-epoch metrics.

## Summaries

Set final scalar outcomes in `run.summary`, including:

- best/final validation metrics
- test metrics
- efficiency metrics
- model size and MACs
- dataset size
- task/head/model family metadata needed for W&B grouping and later artifact matching
- postprocess deployment metrics when available: `embed/latency_median_ms_*`, `embed/size_*`, and `embed/DeltaAP_quant@0.5`

## Reports

- W&B reports are the online presentation path.
- `detseg/plotting.py` is the offline/paper path and emits vector PDFs.
- When both channels are needed, extend `_emit_pdf` carefully so generated PDFs can be mirrored to W&B without losing local vector outputs.
- Keep offline reports reproducible from local JSON/CSV/PDF artifacts; W&B should not be the only source for benchmark claims.
