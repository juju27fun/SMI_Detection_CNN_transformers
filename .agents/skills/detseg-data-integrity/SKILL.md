---
name: detseg-data-integrity
description: Use for P1 data loading, pre-training gates, filtering, decimation, concatenation, visualization/export fidelity, label integrity, manifest checks, and conclusions affected by signal or label reliability.
---

# Detseg Data Integrity

Use this skill for dataset loading, normalization, augmentation, filtering,
decimation, long-sequence assembly, visualization, exported predictions,
SNR/decimation sweeps, preflight gates, or dataset-dependent conclusions.

P1 consumes and audits registered datasets. Route new dataset generation,
repair, registration, and provenance to `particles2SNR-pipeline`; do not promote
or mutate dataset versions from this repository.

## Core Rule

Every data-affecting iteration must ask: did this preserve signal integrity,
label integrity, split integrity, and preprocessing fidelity? Do not rely on
visual inspection alone.

## Required Audit Layers

1. **Provenance**
   - Check `dataset.yaml` has generation parameters, class names, sampling
     frequency, signal lengths, split counts, and audit metadata when available.
   - Treat datasets missing `generation_params` as legacy unless the task is
     explicitly to repair or document them.

2. **File and label structure**
   - Verify one-to-one `signals/*.npy` and `labels/*.txt`.
   - Validate label rows: 3 columns, numeric, class id in range, center/width in
     `[0, 1]`, left/right bounds inside the signal.
   - Count empty-label background samples separately from particle samples.

3. **Signal integrity**
   - Check length, dtype, NaN/Inf, mean, std, maxabs, RMS, peak-to-RMS, and
     block-RMS coefficient of variation.
   - Report metrics by dataset, split, and class. Avoid pooling classes when
     amplitude scale is class-dependent.
   - Use robust thresholds by default: median/MAD, warning at robust z >= 3,
     severe at robust z >= 5.

4. **Label quality**
   - Track label width distributions, labels near edges, labels wider than 0.5,
     and events per signal.
   - When relevant, run or reproduce the narrow-band envelope tracking audit:
     inside/outside envelope ratio, fraction passing ratio >= 1.5, and duration
     quantiles.

5. **Split and augmentation integrity**
   - Compare YAML counts to actual file counts.
   - Confirm train-only augmentation does not leak into val/test.
   - Report distribution shifts between train/val/test instead of hiding them
     behind global averages.

6. **Long-sequence integrity**
   - Validate `manifest.csv` row count equals long signal count.
   - Reconstruct source segment order, labels, and event counts from manifest.
   - Confirm source segment interiors match outside noise-padded edge regions.
   - Measure join jump ratios and edge/body RMS ratios at concatenation
     boundaries.
   - Treat high block-RMS modulation and high join jumps as waveform integrity
     risks even when labels are correct.

7. **Preprocessing fidelity**
   - Visualization must apply the same normalization/decimation as the run being
     inspected.
   - Decimated long-sequence runs must record and use `decim_segment_length`
     when chunked filtering is intended.
   - Legacy decimation JSONs without `decim_segment_length` should be interpreted
     as global FFT decimation.
   - `AdaptiveBandpassDecimate` performs FFT bandpass plus strided slicing; for
     concatenated long signals, use chunked filtering to avoid leakage across
     artificial joins.
   - Training preflight uses `detseg.preflight_data_gate`; keep its checks
     non-destructive and fail early only in strict mode.

8. **Export/visualization fidelity**
   - `detseg.export_predictions`, `scripts/visualization/visualize_predictions.py`,
     and boundary visualizations must use the same split, normalization,
     decimation, class mapping, and checkpoint metadata as the run under review.
   - Preflight export checks should catch missing checkpoints, missing sibling
     JSON metadata, mismatched class counts, and incompatible postprocess/rebuild
     settings before generating large prediction artifacts.

## Before/After Method

For any proposed pipeline change:

- Run the narrowest audit before changing behavior if a comparable artefact
  exists.
- Apply the change.
- Re-run the same audit on the affected dataset or a smoke dataset.
- Compare before/after for:
  - file/label errors,
  - label width and count changes,
  - robust signal outliers,
  - block-RMS modulation,
  - join metrics for long sequences,
  - tracking-ratio pass fraction.

## Current Entry Points

- Single-segment metadata/count audit: `python -m detseg.audit_dataset --data-dir <dataset> --strict`
- Long-sequence audit: `python -m detseg.audit_long_sequence --data-dir <dataset> --strict`
- Training preflight gate: `python -m detseg.preflight_data_gate --data-dir <dataset> --mode warn|strict`
- Decimation validation: `python -m detseg.validate_decim_rerun`
- Saturation/artifact audit: `python -m detseg.audit_saturation_artifacts`
- Audited long metadata: `python -m detseg.create_audited_long_metadata`
- SNR/long-sequence analysis: `python -m detseg.map_long_sequence_snr` and `python -m detseg.predictions_vs_snr`

## Reporting

Summaries must distinguish:

- structural corruption: missing pairs, invalid labels, NaN/Inf, bad lengths;
- semantic label risk: off-target/wide labels, detector gate drift;
- waveform integrity risk: modulation, discontinuities, filtering leakage;
- reproducibility risk: missing generation params, stale YAML counts.

Write durable findings under the workspace artifact run or tracked `docs/`;
never create an unmanifested project-local report tree.

Use `docs/datasets/DATA_INTEGRITY_TESTING_METHODOLOGY.md` as the methodology source when writing or updating durable audit reports.
