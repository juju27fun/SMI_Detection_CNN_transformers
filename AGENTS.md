# PF Calcul

- For remote pfcalcul GPU work, read `PF_CALCUL_JUPYTER_FIRST_AGENT_PROMPT.md`
  from this directory before launching anything.
- For interactive/fast pfcalcul GPU execution, use the Jupyter RTX PRO runner.
  Do not launch GPU training directly over SSH.

# P1 Codex Instructions

## Project Snapshot

- P1 is the 1D detection and segmentation benchmark project.
- It compares detection backbones/heads and segmentation models on YOLO-format 1D signal datasets.
- Main package: `detseg/`.
- Main W&B project: `Detection_benchmark`.
- P1 intentionally imports profiling helpers from `../P0/training_utils.py`; preserve this dependency unless explicitly refactoring both projects.

## Source Priority

- Prefer current code in `detseg/`, current scripts, and generated JSON schemas over `.claude` docs.
- Use this file for project-wide rules and `.agents/skills/` for focused workflows.
- For dataset generation, filtering, decimation, concatenation, visualization discrepancies, or label reliability, use the `detseg-data-integrity` skill and the methodology in `DATA_INTEGRITY_TESTING_METHODOLOGY.md`.
- Treat `.claude/` as historical migration context only.
- Do not bulk-load `wandb/`, `detseg_output*/`, datasets, or checkpoints unless the task explicitly needs generated results.

## Collaboration And Efficiency

- Use focused skills instead of loading broad historical context.
- For broad investigations, split independent questions by domain: training, metrics, plotting, benchmarking, W&B, or OOD.
- Use parallel exploration only for independent read-only questions.
- Keep implementation local when the next step depends directly on the result.
- Do not duplicate context across skills; link work back to the smallest relevant skill.

## Architecture

- Dataset generation starts from `generate_yolo_dataset.py` and writes YOLO-style folders with `signals/*.npy` and `labels/*.txt`.
- Detection training lives in `detseg/train_detection.py`.
- Segmentation training lives in `detseg/train_segmentation.py`.
- Orchestrators live in `detseg/run_all_detection.py`, `detseg/run_all_segmentation.py`, and `detseg/run_all_ood.py`.
- Cross-task aggregation lives in `detseg/aggregate_leaderboard.py`.
- Publication plotting lives in `detseg/plotting.py`.
- Metrics live under `detseg/metrics/`.
- Models live under `detseg/models/`.

## Model And Task Map

- Detection primary metric: `mAP@0.5`.
- Segmentation primary metric: `mIoU`.
- Cross-task ranking metric: `test/mAP@0.5`; segmentation produces this via mask-to-interval conversion.
- Detection classes: `2um`, `4um`, `10um`.
- Segmentation classes: `background`, `2um`, `4um`, `10um`.
- Detection backbones include `fcn1d`, `resnet1d`, `inception1d`, `tcn1d`, and later enrichment models when present.
- Segmentation models include `phasenet`, `ecg_delnet`, `ed_tcn`, `ms_tcn`, `patchtst`, and `swin1d`.

## Commands

- Detection single run:
  `python -m detseg.train_detection --backbone fcn1d --epochs 50 --batch-size 32 --lr 2e-3 --seed 42 --run-id run42 --data-dir data/yolo/canonical/yolo_dataset_v3 --output-dir outputs/detection/detseg_output --wandb-offline`
- Segmentation single run:
  `python -m detseg.train_segmentation --model phasenet --epochs 50 --batch-size 32 --lr 2e-3 --seed 42 --run-id run42 --data-dir data/yolo/canonical/yolo_dataset_v3 --output-dir outputs/segmentation/detseg_output_seg --wandb-offline`
- Detection benchmark:
  `python -m detseg.run_all_detection --backbones fcn1d,resnet1d,inception1d,tcn1d --seeds 42,123,7 --epochs 50 --output-dir outputs/detection/detseg_output --wandb-offline`
- Segmentation benchmark:
  `python -m detseg.run_all_segmentation --models phasenet,ecg_delnet,ed_tcn,ms_tcn,patchtst,swin1d --seeds 42,123,7 --epochs 50 --output-dir outputs/segmentation/detseg_output_seg --wandb-offline`
- Matched-budget segmentation benchmark:
  `python -m detseg.run_all_segmentation --models phasenet,ecg_delnet,ed_tcn,ms_tcn,patchtst,swin1d --seeds 42,123,7 --epochs 50 --param-budget 2000000 --skip-macs --output-dir outputs/segmentation/detseg_output_seg --wandb-offline`
- OOD for all checkpoints:
  `python -m detseg.run_all_ood --detection-dir outputs/detection/detseg_output --segmentation-dir outputs/segmentation/detseg_output_seg`
- Dataset metadata/count audit:
  `python -m detseg.audit_dataset --data-dir data/yolo/canonical/yolo_dataset_v3 --strict`
- Long-sequence integrity audit:
  `python -m detseg.audit_long_sequence --data-dir data/yolo/long_sequence/yolo_dataset_long_wave4 --strict`
- Cross-task aggregation:
  `python -m detseg.aggregate_leaderboard --detection-dir outputs/detection/detseg_output --segmentation-dir outputs/segmentation/detseg_output_seg --output-dir outputs/combined/detseg_output_combined`
- Publication figures:
  `python -m detseg.plotting`
- Smoke tests:
  `python -m detseg.tests.smoke_train`, `python -m detseg.tests.smoke_seg`, `python -m detseg.tests.smoke_ood`.

## Metrics

- Per-epoch keys must follow the exact W&B names in the `detseg-metrics` skill.
- `val/accuracy` is a cross-task alias: detection uses `val/mAP@0.5`, segmentation uses `val/mIoU`.
- Test summaries must include task-native metrics and the cross-task `test/mAP@0.5`.
- Efficiency metrics include median/p95 latency, peak RAM, model size MB, and MACs.
- OOD metrics use the `noise_ood/` namespace.

## Outputs

- Training writes `<output_dir>/runs/<run_tag>.json`.
- Checkpoints are saved as `<run_tag>_best.pth`.
- Orchestrators write `summary.csv`, `summary_by_model.csv`, and `leaderboard.md`.
- Cross-task aggregation writes the same files under `outputs/combined/detseg_output_combined/`.
- Paper figures are PDFs under `outputs/combined/detseg_output_combined/figures/`.

## Verification

- Use the narrowest smoke test or CLI dry run first.
- For data-affecting changes, run the narrowest applicable data-integrity audit before/after the change: file-label pairing, label bounds, signal NaN/Inf/lengths, robust amplitude/modulation stats, split counts, and long-sequence join metrics when applicable.
- For training changes, test both detection and segmentation when shared code is touched.
- For metric changes, run aggregation and confirm expected CSV/JSON keys.
- For plotting changes, regenerate the affected PDF and verify it remains vector PDF.
- For OOD changes, run `smoke_ood` or a single checkpoint evaluation.

## Skill Map

- `detseg-training`: detection and segmentation training loops, losses, checkpoints, profiling, and JSON export.
- `detseg-metrics`: metric names, config schema, cross-task aliases, leaderboard keys, and efficiency metrics.
- `detseg-plotting`: publication figures, palettes, canvas rules, figure generators, and PDF validation.
- `detseg-benchmarking`: orchestrators, result directories, aggregation, ranking, and benchmark matrix changes.
- `detseg-data-integrity`: dataset generation, filtering, decimation, concatenation, visualization discrepancies, labels, manifests, split integrity, and signal reliability audits.
- `wandb`: P1 W&B initialization, offline/no-W&B behavior, summaries, and report workflow.
- `ood-evaluation`: noise/OOD scoring, MSP/Energy, AUROC/FPR95/AUPR, and JSON outputs.

## Done Criteria

- Summarize changed files and behavior.
- Report commands run and results.
- Mention skipped expensive checks and residual risk.
