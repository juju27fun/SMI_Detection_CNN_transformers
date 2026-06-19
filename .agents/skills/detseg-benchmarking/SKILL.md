---
name: detseg-benchmarking
description: Use for P1 benchmark orchestrators, detection/segmentation run matrices, OOD orchestration, aggregation, leaderboards, generated run JSONs, and cross-task comparisons.
---

# Detseg Benchmarking

Use this skill when editing benchmark orchestration or result aggregation.

## Orchestrators

- Detection: `python -m detseg.run_all_detection`.
- Segmentation: `python -m detseg.run_all_segmentation`.
- OOD: `python -m detseg.run_all_ood`.
- Aggregation: `python -m detseg.aggregate_leaderboard`.

## Outputs

Each task orchestrator writes:

- `<output_dir>/runs/*.json`
- `<output_dir>/summary.csv`
- `<output_dir>/summary_by_model.csv`
- `<output_dir>/leaderboard.md`

The cross-task aggregator writes combined outputs to `detseg_output_combined/`.

## Cross-Task Aggregation

- Load detection JSONs from `detseg_output/runs/`.
- Load segmentation JSONs from `detseg_output_seg/runs/`.
- Load OOD JSONs beside checkpoints when present.
- Rank all rows by `test/mAP@0.5`.
- Retain task-native metrics such as segmentation `mIoU`.

## Benchmark Matrix

- Default detection set: `fcn1d`, `resnet1d`, `inception1d`, `tcn1d`.
- Default segmentation set: `phasenet`, `ecg_delnet`, `ed_tcn`, `ms_tcn`, `patchtst`, `swin1d`.
- Seeds commonly include `42`, `123`, and `7`.
- Use `--skip-existing`, `--aggregate-only`, or `--dry-run` where available before expensive runs.

## Validation

- For orchestration changes, use a small matrix with one model and one seed.
- For aggregation changes, re-run aggregation on existing JSONs.
- For leaderboard changes, inspect both `summary.csv` and `leaderboard.md`.
- Do not manually edit generated leaderboards as a substitute for fixing aggregation.
