# Compatibility Aliases

Date: 2026-06-19

P1 keeps selected root-level symlinks for older commands, notebooks, and historical notes. These aliases are compatibility paths only: canonical source code lives under `detseg/` and `scripts/`, canonical documentation under `docs/`, canonical datasets under `data/`, and canonical generated outputs under `outputs/`.

On 2026-06-29, root output/log aliases were retired to keep the repository root
clean. Use canonical `outputs/...` paths instead.

Dataset aliases are intentionally not kept at the repository root. Use canonical
paths under `data/yolo/...` for all dataset arguments.

New code should import reusable helpers from `detseg`, not from root-level script aliases.

| Alias | Canonical target | Category | Policy |
| --- | --- | --- | --- |
| `DATASET_STATUS.md` | `docs/datasets/DATASET_STATUS.md` | `docs` | `temporary compatibility` |
| `DECIMATION_RERUN_POLICY.md` | `docs/experiments/DECIMATION_RERUN_POLICY.md` | `docs` | `temporary compatibility` |
| `DETECTION_DESIGN.md` | `docs/methods/DETECTION_DESIGN.md` | `docs` | `temporary compatibility` |
| `IMPLEMENTATION_PLAN.md` | `docs/archive/experiments/IMPLEMENTATION_PLAN.md` | `docs` | `retired historical plan` |
| `Support_Functions.py` | `scripts/analysis/Support_Functions.py` | `scripts` | `temporary compatibility` |
| `TAB_1_Signal_Analysis.py` | `scripts/analysis/TAB_1_Signal_Analysis.py` | `scripts` | `temporary compatibility` |
| `YOLO_DATASET.md` | `docs/datasets/YOLO_DATASET.md` | `docs` | `temporary compatibility` |
| `audit_reports` | `outputs/audits/audit_reports` | `visualizations/audits` | `retired 2026-06-29` |
| `compare_v2_v3.py` | `scripts/analysis/compare_v2_v3.py` | `scripts` | `temporary compatibility` |
| `create_anki_apkg.py` | `scripts/revision/create_anki_apkg.py` | `scripts` | `temporary compatibility` |
| `create_anki_revision_csv.py` | `scripts/revision/create_anki_revision_csv.py` | `scripts` | `temporary compatibility` |
| `detseg_output_Particles2SNR_F_c1_3class` | `outputs/detection/detseg_output_Particles2SNR_F_c1_3class` | `outputs` | `retired 2026-06-29` |
| `detseg_output_Particles2SNR_F_c1_4class_lim10` | `outputs/detection/detseg_output_Particles2SNR_F_c1_4class_lim10` | `outputs` | `retired 2026-06-29` |
| `detseg_output_Particles2SNR_F_c1_4class_lim10_segmentation` | `outputs/segmentation/detseg_output_Particles2SNR_F_c1_4class_lim10_segmentation` | `outputs` | `retired 2026-06-29` |
| `detseg_output_combined` | `outputs/legacy/detseg_output_combined` | `outputs` | `retired 2026-06-29` |
| `detseg_output_decim_long` | `outputs/decimation/detseg_output_decim_long` | `outputs` | `retired 2026-06-29` |
| `detseg_output_decim_long_zoo4_stage` | `outputs/legacy/decimation/detseg_output_decim_long_zoo4_stage` | `outputs` | `retired 2026-06-29` |
| `detseg_output_gradcam_color_eval` | `outputs/gradcam/detseg_output_gradcam_color_eval` | `outputs` | `retired 2026-06-29` |
| `detseg_output_gradcam_colorbar_eval` | `outputs/gradcam/detseg_output_gradcam_colorbar_eval` | `outputs` | `retired 2026-06-29` |
| `detseg_output_long_eval` | `outputs/legacy/decimation/detseg_output_long_eval` | `outputs` | `retired 2026-06-29` |
| `detseg_output_particles2SNR_c1_4class_lim10` | `outputs/detection/detseg_output_particles2SNR_c1_4class_lim10` | `outputs` | `retired 2026-06-29` |
| `detseg_output_particles2SNR_c1_detection_gpu` | `outputs/detection/detseg_output_particles2SNR_c1_detection_gpu` | `outputs` | `retired 2026-06-29` |
| `detseg_output_particles2SNR_c1_segmentation_gpu` | `outputs/segmentation/detseg_output_particles2SNR_c1_segmentation_gpu` | `outputs` | `retired 2026-06-29` |
| `detseg_output_particles2SNR_c1_segmentation_transformers_budget1m` | `outputs/segmentation/detseg_output_particles2SNR_c1_segmentation_transformers_budget1m` | `outputs` | `retired 2026-06-29` |
| `detseg_output_phase3` | `outputs/legacy/detseg_output_phase3` | `outputs` | `retired 2026-06-29` |
| `detseg_output_phase4_v0` | `outputs/legacy/detseg_output_phase4_v0` | `outputs` | `retired 2026-06-29` |
| `detseg_output_phase4_v3` | `outputs/legacy/detseg_output_phase4_v3` | `outputs` | `retired 2026-06-29` |
| `detseg_output_seg` | `outputs/segmentation/detseg_output_seg` | `outputs` | `retired 2026-06-29` |
| `detseg_output_wave8_postbandpass_50ep` | `outputs/decimation/detseg_output_wave8_postbandpass_50ep` | `outputs` | `retired 2026-06-29` |
| `detseg_output_wave8_postbandpass_probe` | `outputs/decimation/detseg_output_wave8_postbandpass_probe` | `outputs` | `retired 2026-06-29` |
| `enrich_dataset_v2_fixed2.py` | `scripts/datasets/enrich_dataset_v2_fixed2.py` | `scripts` | `temporary compatibility` |
| `generate_long_sequence_dataset.py` | `scripts/datasets/generate_long_sequence_dataset.py` | `scripts` | `temporary compatibility` |
| `generate_yolo_dataset.py` | `scripts/datasets/generate_yolo_dataset.py` | `scripts` | `temporary compatibility` |
| `logs` | `outputs/logs/logs` | `logs/tracking` | `retired 2026-06-29` |
| `visualizations` | `outputs/figures/visualizations` | `visualizations/audits` | `retired 2026-06-29` |
| `visualize_boundaries.py` | `scripts/visualization/visualize_boundaries.py` | `scripts` | `temporary compatibility` |
| `visualize_predictions.py` | `scripts/visualization/visualize_predictions.py` | `scripts` | `temporary compatibility` |
| `wandb` | `outputs/wandb/wandb` | `logs/tracking` | `retired 2026-06-29` |
