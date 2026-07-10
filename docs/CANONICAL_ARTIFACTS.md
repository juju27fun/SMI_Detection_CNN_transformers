# Canonical P1 Artifacts

Date: 2026-06-16

This file is the paper-facing registry. Results not listed here must not be used
as primary evidence without first updating this registry.

## Datasets

| Role | Canonical path | Reporting status |
| --- | --- | --- |
| Trusted single-segment detection/segmentation dataset | `data/yolo/canonical/yolo_dataset_v3` | Canonical for new single-segment benchmarks. |
| Trusted source-named single-segment variant | `data/yolo/canonical/yolo_dataset_v3_source_named` | Use when source provenance needs to be inspected. |
| Current hard C1 4-class train/val/test dataset | `data/yolo/canonical/particles2snr_f_c1_4class_lim10_trainval` | Canonical C1 dataset for current supervised and SSL downstream work. |
| Lowercase historical C1 naming variant | `data/yolo/canonical/particles2snr_c1_4class_lim10_trainval` | Keep for compatibility; prefer the `particles2snr_f_*` path in new reports. |
| Trusted audited long-sequence dataset | `data/yolo/long_sequence/yolo_dataset_long_wave4_audited` | Preferred long-sequence source for strict-gated decimation reruns. |
| Validated Wave 4 long-sequence dataset | `data/yolo/long_sequence/yolo_dataset_long_wave4` | Valid long-sequence source when embedded zero-warning metadata is not required. |

## Results

| Role | Canonical path | Reporting rule |
| --- | --- | --- |
| Hard C1 detection outputs | `outputs/detection/detseg_output_Particles2SNR_F_c1_4class_lim10` | May be reported with dataset status disclosed. |
| Hard C1 segmentation outputs | `outputs/segmentation/detseg_output_Particles2SNR_F_c1_4class_lim10_segmentation` | May be reported with dataset status disclosed. |
| Corrected long-sequence decimation outputs | `outputs/decimation/detseg_output_decim_long` | Primary only for runs recording `decim_segment_length=16384`. |
| Current cross-task aggregation outputs | `outputs/combined/detseg_output_combined` | Preferred location for newly aggregated detection/segmentation leaderboards. |
| Wave 8 post-bandpass decimation outputs | `outputs/decimation/detseg_output_wave8_postbandpass_50ep` | Candidate paper evidence if launch/audit metadata match the current policy. |
| Dataset audits and preflight reports | `outputs/audits/` | Required supporting evidence for any dataset or rerun claim. |

## Exclusions

- Do not use `data/yolo/legacy/yolo_dataset_long` for primary long-sequence claims.
- Do not report D>1 long-sequence runs as corrected unless their JSON metadata
  records `decim_segment_length=16384`.
- Do not describe local P1 `patchtst` or `swin1d` runs as pretrained models.
