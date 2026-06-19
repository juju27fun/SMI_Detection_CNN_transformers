# Compatibility Aliases

Date: 2026-06-19

P1 keeps root-level symlinks for older commands, notebooks, and historical notes. These aliases are compatibility paths only: canonical source code lives under `detseg/` and `scripts/`, canonical documentation under `docs/`, canonical datasets under `data/`, and canonical generated outputs under `outputs/`.

New code should import reusable helpers from `detseg`, not from root-level script aliases.

| Alias | Canonical target | Category | Policy |
| --- | --- | --- | --- |
| `DATASET_STATUS.md` | `docs/datasets/DATASET_STATUS.md` | `docs` | `temporary compatibility` |
| `DECIMATION_RERUN_POLICY.md` | `docs/experiments/DECIMATION_RERUN_POLICY.md` | `docs` | `temporary compatibility` |
| `DETECTION_DESIGN.md` | `docs/methods/DETECTION_DESIGN.md` | `docs` | `temporary compatibility` |
| `IMPLEMENTATION_PLAN.md` | `docs/experiments/IMPLEMENTATION_PLAN.md` | `docs` | `temporary compatibility` |
| `Support_Functions.py` | `scripts/analysis/Support_Functions.py` | `scripts` | `temporary compatibility` |
| `TAB_1_Signal_Analysis.py` | `scripts/analysis/TAB_1_Signal_Analysis.py` | `scripts` | `temporary compatibility` |
| `YOLO_DATASET.md` | `docs/datasets/YOLO_DATASET.md` | `docs` | `temporary compatibility` |
| `audit_reports` | `outputs/audits/audit_reports` | `visualizations/audits` | `local compatibility` |
| `compare_v2_v3.py` | `scripts/analysis/compare_v2_v3.py` | `scripts` | `temporary compatibility` |
| `create_anki_apkg.py` | `scripts/revision/create_anki_apkg.py` | `scripts` | `temporary compatibility` |
| `create_anki_revision_csv.py` | `scripts/revision/create_anki_revision_csv.py` | `scripts` | `temporary compatibility` |
| `detseg_output_Particles2SNR_F_c1_3class` | `outputs/detection/detseg_output_Particles2SNR_F_c1_3class` | `outputs` | `local compatibility` |
| `detseg_output_Particles2SNR_F_c1_4class_lim10` | `outputs/detection/detseg_output_Particles2SNR_F_c1_4class_lim10` | `outputs` | `local compatibility` |
| `detseg_output_Particles2SNR_F_c1_4class_lim10_segmentation` | `outputs/segmentation/detseg_output_Particles2SNR_F_c1_4class_lim10_segmentation` | `outputs` | `local compatibility` |
| `detseg_output_combined` | `outputs/legacy/detseg_output_combined` | `outputs` | `local compatibility` |
| `detseg_output_decim_long` | `outputs/decimation/detseg_output_decim_long` | `outputs` | `local compatibility` |
| `detseg_output_decim_long_zoo4_stage` | `outputs/decimation/detseg_output_decim_long_zoo4_stage` | `outputs` | `local compatibility` |
| `detseg_output_gradcam_color_eval` | `outputs/gradcam/detseg_output_gradcam_color_eval` | `outputs` | `local compatibility` |
| `detseg_output_gradcam_colorbar_eval` | `outputs/gradcam/detseg_output_gradcam_colorbar_eval` | `outputs` | `local compatibility` |
| `detseg_output_long_eval` | `outputs/decimation/detseg_output_long_eval` | `outputs` | `local compatibility` |
| `detseg_output_particles2SNR_c1_4class_lim10` | `outputs/detection/detseg_output_particles2SNR_c1_4class_lim10` | `outputs` | `local compatibility` |
| `detseg_output_particles2SNR_c1_detection_gpu` | `outputs/detection/detseg_output_particles2SNR_c1_detection_gpu` | `outputs` | `local compatibility` |
| `detseg_output_particles2SNR_c1_segmentation_gpu` | `outputs/segmentation/detseg_output_particles2SNR_c1_segmentation_gpu` | `outputs` | `local compatibility` |
| `detseg_output_particles2SNR_c1_segmentation_transformers_budget1m` | `outputs/segmentation/detseg_output_particles2SNR_c1_segmentation_transformers_budget1m` | `outputs` | `local compatibility` |
| `detseg_output_phase3` | `outputs/legacy/detseg_output_phase3` | `outputs` | `local compatibility` |
| `detseg_output_phase4_v0` | `outputs/legacy/detseg_output_phase4_v0` | `outputs` | `local compatibility` |
| `detseg_output_phase4_v3` | `outputs/legacy/detseg_output_phase4_v3` | `outputs` | `local compatibility` |
| `detseg_output_seg` | `outputs/segmentation/detseg_output_seg` | `outputs` | `local compatibility` |
| `detseg_output_wave8_postbandpass_50ep` | `outputs/decimation/detseg_output_wave8_postbandpass_50ep` | `outputs` | `local compatibility` |
| `detseg_output_wave8_postbandpass_probe` | `outputs/decimation/detseg_output_wave8_postbandpass_probe` | `outputs` | `local compatibility` |
| `enrich_dataset_v2_fixed2.py` | `scripts/datasets/enrich_dataset_v2_fixed2.py` | `scripts` | `temporary compatibility` |
| `generate_long_sequence_dataset.py` | `scripts/datasets/generate_long_sequence_dataset.py` | `scripts` | `temporary compatibility` |
| `generate_yolo_dataset.py` | `scripts/datasets/generate_yolo_dataset.py` | `scripts` | `temporary compatibility` |
| `logs` | `outputs/logs/logs` | `logs/tracking` | `local compatibility` |
| `visualizations` | `outputs/figures/visualizations` | `visualizations/audits` | `local compatibility` |
| `visualize_boundaries.py` | `scripts/visualization/visualize_boundaries.py` | `scripts` | `temporary compatibility` |
| `visualize_predictions.py` | `scripts/visualization/visualize_predictions.py` | `scripts` | `temporary compatibility` |
| `wandb` | `outputs/wandb/wandb` | `logs/tracking` | `local compatibility` |
| `yolo_dataset` | `data/yolo/legacy/yolo_dataset` | `datasets` | `local compatibility` |
| `yolo_dataset_Particles2SNR_F_c1_4class_lim10_trainval` | `data/yolo/canonical/particles2snr_f_c1_4class_lim10_trainval` | `datasets` | `local compatibility` |
| `yolo_dataset_long` | `data/yolo/legacy/yolo_dataset_long` | `datasets` | `local compatibility` |
| `yolo_dataset_long_wave4` | `data/yolo/long_sequence/yolo_dataset_long_wave4` | `datasets` | `local compatibility` |
| `yolo_dataset_long_wave4_audited` | `data/yolo/long_sequence/yolo_dataset_long_wave4_audited` | `datasets` | `local compatibility` |
| `yolo_dataset_long_wave8_postbandpass` | `data/yolo/long_sequence/yolo_dataset_long_wave8_postbandpass` | `datasets` | `local compatibility` |
| `yolo_dataset_long_wave8_postbandpass_audited` | `data/yolo/long_sequence/yolo_dataset_long_wave8_postbandpass_audited` | `datasets` | `local compatibility` |
| `yolo_dataset_particles2SNR_c1_4class_lim10_trainval` | `data/yolo/canonical/particles2snr_c1_4class_lim10_trainval` | `datasets` | `local compatibility` |
| `yolo_dataset_v3` | `data/yolo/canonical/yolo_dataset_v3` | `datasets` | `local compatibility` |
| `yolo_dataset_v3_source_named` | `data/yolo/canonical/yolo_dataset_v3_source_named` | `datasets` | `local compatibility` |
