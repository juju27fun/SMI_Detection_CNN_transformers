# P1 Migration Manifest

Date: 2026-06-16

The migration moved P1 from an experiment-accumulation layout to a paper-facing
layout. No datasets or checkpoints were deleted.

## Main moves

| Category | Old location pattern | New location |
| --- | --- | --- |
| Canonical YOLO datasets | `yolo_dataset_v3*`, `yolo_dataset_*Particles2SNR*` | `data/yolo/canonical/` |
| Long-sequence datasets | `yolo_dataset_long_wave*` | `data/yolo/long_sequence/` |
| Legacy datasets | `yolo_dataset`, `yolo_dataset_long` | `data/yolo/legacy/` |
| Detection outputs | `detseg_output_*c1*`, detection roots | `outputs/detection/` |
| Segmentation outputs | `detseg_output_*seg*` | `outputs/segmentation/` |
| Decimation outputs | `detseg_output_decim*`, `detseg_output_wave8*`, long eval | `outputs/decimation/` |
| Historical outputs | `detseg_output_phase*`, combined output, retired scratch/eval decimation roots | `outputs/legacy/` |
| Audits | `audit_reports`, root `*_audit.json`, `*_preflight.json` | `outputs/audits/` |
| Visualizations | `visualizations`, comparison PDFs | `outputs/figures/` |
| Logs | `logs` | `outputs/logs/` |
| Dataset scripts | root dataset generators | `scripts/datasets/` |
| Analysis scripts | root analysis/comparison scripts | `scripts/analysis/` |
| Visualization scripts | root visualization scripts | `scripts/visualization/` |
| Project docs | root method/dataset/experiment docs | `docs/` |

Compatibility symlinks were created for high-use former paths. Root output/log
aliases were retired on 2026-06-29 to keep the repository root clean. The
current alias registry is `docs/COMPATIBILITY_ALIASES.md`.
