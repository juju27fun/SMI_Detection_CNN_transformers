# P1 Project Structure

Date: 2026-06-16

P1 is organized around the supervised detection and segmentation workflow.

## Layout

| Folder | Purpose |
| --- | --- |
| `detseg/` | Main Python package: data loading, models, losses, metrics, training, evaluation. |
| `scripts/datasets/` | Dataset generation, enrichment, and long-sequence construction entry points. |
| `scripts/analysis/` | Analysis and comparison scripts. |
| `scripts/visualization/` | Visualization entry points. |
| `scripts/revision/` | Thesis/revision helper scripts. |
| `docs/datasets/` | Dataset provenance, audits, and trust policy. |
| `docs/methods/` | Detection, segmentation, and method design notes. |
| `docs/experiments/` | Experiment plans, rerun policies, and comparison reports. |
| `docs/revision/` | Thesis/revision material. |
| `docs/archive/` | Historical plans and completed reports retained for provenance only. |
| `data/yolo/canonical/` | Datasets allowed for current reporting. |
| `data/yolo/long_sequence/` | Long-sequence datasets and audited long-sequence variants. |
| `data/yolo/legacy/` | Historical datasets kept for traceability. |
| `outputs/detection/` | Detection run outputs and leaderboards. |
| `outputs/segmentation/` | Segmentation run outputs and leaderboards. |
| `outputs/decimation/` | Decimation and long-sequence rerun outputs. |
| `outputs/gradcam/` | Grad-CAM outputs. |
| `outputs/combined/` | Current cross-task aggregation outputs. |
| `outputs/figures/` | Figures and visual reports. |
| `outputs/audits/` | Dataset audits and preflight reports. |
| `outputs/logs/` | Launch and training logs. |
| `outputs/legacy/` | Historical runs not used as primary paper evidence. |

## Compatibility

Former root-level output and script paths may exist as symlinks for older
commands or notebooks. Dataset aliases are not kept at the repository root; new
work must use the canonical `data/yolo/...` paths listed above.

See `docs/README.md` for the current documentation entry points.
