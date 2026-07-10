# Legacy P1 Artifacts

Date: 2026-06-16

Legacy artifacts are kept for traceability and comparison, not for primary
paper claims.

## Datasets

| Path | Legacy reason |
| --- | --- |
| `data/yolo/legacy/yolo_dataset_long` | Historical long-sequence dataset with known join-discontinuity and RMS modulation risks. |

## Outputs

| Path | Legacy reason |
| --- | --- |
| `outputs/legacy/detseg_output_phase3` | Historical phase-style benchmark root; useful for provenance, not current naming. |
| `outputs/legacy/detseg_output_phase4_v0` | Historical phase-style benchmark root. |
| `outputs/legacy/detseg_output_phase4_v3` | Historical phase-style benchmark root. |
| `outputs/legacy/detseg_output_combined` | Combined historical output root. |
| `outputs/legacy/decimation/detseg_output_decim_long_zoo4_stage` | Historical staging run; not a primary decimation result. |
| `outputs/legacy/decimation/detseg_output_long_eval` | Historical long-eval scratch output; not a primary decimation result. |

## Rule

If a legacy artifact becomes necessary for a figure or comparison, cite it as
historical and state the limitation that makes it non-canonical.
