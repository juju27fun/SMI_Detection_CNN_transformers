---
name: ood-evaluation
description: Use for P1 noise/OOD evaluation, head-aware MSP and Energy scoring, run_ood.py, run_all_ood.py, AUROC/FPR95/AUPR metrics, checkpoint metadata recovery, and OOD JSON aggregation.
---

# OOD Evaluation

Use this skill when changing OOD scoring, OOD run orchestration, or OOD aggregation.

## Entry Points

- Single checkpoint: `python -m detseg.run_ood`.
- All checkpoints: `python -m detseg.run_all_ood`.

## Data Split

- In-distribution samples come from the normal test split.
- OOD samples are identified by the project convention, typically filename prefixes such as `noise_test_*`.
- `--split` supports `test` and `val`; make sure `--noise-prefix` matches that split's filenames.
- Preserve deterministic ordering when exporting JSONs.

## Scores

- MSP: max softmax probability.
- Energy: energy score computed from logits.
- Compute scores for both in-distribution and OOD samples.
- Detection scoring is head-aware and supports YOLO tensor output, FCOS dict output, and DETR dict output.
- Segmentation scoring computes dense logits over masks.

## Metrics

Use the `noise_ood/` namespace:

- `noise_ood/auroc_msp`
- `noise_ood/auroc_energy`
- `noise_ood/fpr95_msp`
- `noise_ood/fpr95_energy`
- `noise_ood/aupr_msp`
- `noise_ood/aupr_energy`
- `noise_ood/avg_max_softmax_id`
- `noise_ood/avg_max_softmax_noise`
- `noise_ood/avg_energy_id`
- `noise_ood/avg_energy_noise`
- `noise_ood/num_noise_samples`

## Outputs

- Single OOD runs write `<ckpt_stem>_ood.json` beside the checkpoint.
- Aggregation joins OOD JSONs into `detseg_output_combined` outputs when available.
- Checkpoint parsing accepts both legacy `{model}-detection-seed..._best.pth` and head-aware `{model}-{yolo|fcos|detr}-seed..._best.pth` names.
- `run_ood` can recover `head`, `param_budget`, class count, and other rebuild metadata from the sibling run JSON under `<ckpt_dir>/runs/` or `--runs-dir`.
- `run_all_ood` supports `--head-filter`, `--force`, `--dry-run`, `--device auto|cpu|cuda`, and custom `--runs-dir`.

## Validation

- Run `python -m detseg.tests.smoke_ood` when available.
- For full outputs, run one checkpoint first before `run_all_ood`.
- Confirm OOD JSON keys match the canonical names above.
- For FCOS/DETR changes, validate at least one checkpoint or unit path per affected head because output shapes differ.
