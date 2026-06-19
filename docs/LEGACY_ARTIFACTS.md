# Legacy P1 Artifacts

Date: 2026-06-16

Legacy artifacts are kept for traceability and comparison, not for primary
paper claims.

## Datasets

| Path | Legacy reason |
| --- | --- |
| `data/yolo/legacy/yolo_dataset` | Historical single-segment dataset with stale YAML counts and incomplete provenance. |
| `data/yolo/legacy/yolo_dataset_long` | Historical long-sequence dataset with known join-discontinuity and RMS modulation risks. |

## Outputs

| Path | Legacy reason |
| --- | --- |
| `outputs/legacy/detseg_output_phase3` | Historical phase-style benchmark root; useful for provenance, not current naming. |
| `outputs/legacy/detseg_output_phase4_v0` | Historical phase-style benchmark root. |
| `outputs/legacy/detseg_output_phase4_v3` | Historical phase-style benchmark root. |
| `outputs/legacy/detseg_output_combined` | Combined historical output root. |

## Rule

If a legacy artifact becomes necessary for a figure or comparison, cite it as
historical and state the limitation that makes it non-canonical.
