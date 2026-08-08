---
name: detseg-benchmarking
description: Use for P1 benchmark orchestrators, detection/segmentation/OOD run matrices, decimation sweeps, postprocess enrichment, aggregation, leaderboards, generated run JSONs, and cross-task comparisons.
---

# Detseg Benchmarking

Use this skill when editing benchmark orchestration, result aggregation, leaderboard schemas, run matrices, `detseg/benchmark_tables.py`, or batch postprocess/decimation workflows.

## Orchestrators

- Detection: `python -m detseg.run_all_detection`.
- Segmentation: `python -m detseg.run_all_segmentation`.
- OOD: `python -m detseg.run_all_ood`.
- Decimation sweep: `python -m detseg.run_decim_sweep`.
- Aggregation: `python -m detseg.aggregate_leaderboard`.
- Postprocess enrichment: `python -m detseg.postprocess`.

## Outputs

Place every output directory below a manifested
`artifacts/SMI_Detection_CNN_transformers/<task>/<run-id>/`. Each task
orchestrator writes:

- `<output_dir>/runs/*.json`
- `<output_dir>/summary.csv`
- detection: `<output_dir>/summary_by_backbone.csv`
- segmentation: `<output_dir>/summary_by_model.csv`
- decimation sweep: `<output_dir>/summary_by_backbone_decim.csv`
- `<output_dir>/leaderboard.md`

Write cross-task aggregation below
`artifacts/SMI_Detection_CNN_transformers/combined/<run-id>/`.

## Cross-Task Aggregation

- Load detection JSONs from `<detection-dir>/runs/`.
- Load segmentation JSONs from `<segmentation-dir>/runs/`.
- Load OOD JSONs beside checkpoints when present.
- Rank all rows by `test/mAP@0.5`.
- Retain task-native metrics such as segmentation `mIoU`.
- Preserve efficiency columns: params, MACs, model size, median latency, peak RAM.
- Preserve budget columns: `param_budget` and `budget_params_actual`.

## Benchmark Matrix

- Default detection set: `fcn1d`, `resnet1d`, `inception1d`, `tcn1d`, `conv1d_gap`, `swin1d`, `convnext1d`.
- Detection heads are `yolo`, `fcos`, and `detr`; `--heads` expands the grid to backbones x heads x seeds.
- Default segmentation set: `phasenet`, `ecg_delnet`, `ed_tcn`, `ms_tcn`, `patchtst`, `swin1d`.
- Seeds commonly include `42`, `123`, and `7`.
- Use `--skip-existing`, `--aggregate-only`, or `--dry-run` where available before expensive runs.
- Orchestrators can forward `--param-budget`, per-family LR, warmup, data-audit settings, and W&B/no-W&B flags.
- Detection orchestration forwards AMP, gradient clipping, head choice, and postprocess settings.
- Segmentation orchestration forwards MACs mode/skip-macs and postprocess settings.

## Postprocess And Deployment Metrics

- Detection and segmentation orchestrators enable `detseg.postprocess` by default; use `--no-postprocess` to skip it.
- Postprocess adds `embed/latency_median_ms_cpu`, `embed/latency_median_ms_cuda`, `embed/latency_median_ms_onnx_cpu`, `latency_scaling`, `embed/size_fp32_mb`, `embed/size_int8_mb`, `embed/size_ratio`, and optionally `embed/DeltaAP_quant@0.5`.
- `--postprocess-with-deltaap` is slow and requires data access for mAP comparison.
- `--postprocess-scaling-device cpu|cuda` controls latency-scaling device.

## Decimation Sweeps

- `detseg.run_decim_sweep` evaluates detection across decimation factors and writes per-run and grouped summaries.
- Group decimation results by backbone, head, `decim_factor`, input length, and seed.
- For long-sequence datasets, preserve `decim_segment_length` so chunked filtering is distinguishable from legacy global FFT decimation.

## Validation

- For orchestration changes, use a small matrix with one model and one seed.
- For aggregation changes, re-run aggregation on existing JSONs.
- For leaderboard changes, inspect both `summary.csv` and `leaderboard.md`.
- Do not manually edit generated leaderboards as a substitute for fixing aggregation.
- For postprocess changes, run one finished JSON through `detseg.postprocess` before launching a full matrix.
- For decimation changes, run the data integrity/preflight checks from `detseg-data-integrity`.
