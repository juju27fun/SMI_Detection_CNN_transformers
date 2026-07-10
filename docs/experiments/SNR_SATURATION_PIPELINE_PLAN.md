# SNR, Noise, And Saturation Pipeline Plan

Date: 2026-05-22

This plan connects the new `particles2SNR_pipeline` particle analysis, the `P0`
Conv1DGAP classification benchmark, and the `P1` detection dataset flow. The
goal is to justify the noise/SNR behavior of the particle classes, define an
SNR threshold for `unknown` events, and prevent saturation or join artifacts
from corrupting `.npy` datasets.

## Goals

- Measure whether `2um`, `4um`, and `10um` have the same noise distribution.
- Decide whether the current particles2SNR SNR calculation is useful per sample or
  should be augmented by class-level noise tendencies.
- Plot SNR by class with mean, standard deviation, and distribution-shape
  checks.
- Plot Conv1DGAP accuracy as a function of SNR and identify the knee where the
  accuracy curve stops improving strongly.
- Use the selected knee as the SNR limit below which an event should be
  classified as `unknown`.
- Detect saturation start/end intervals, not just saturated files.
- Remove or mask saturated regions without cutting valid particles that began
  before saturation.
- Integrate saturation management into the P1 long-sequence data flow, where
  padding/filtering junctions can create unsafe regions.

## Current Anchors

- `particles2SNR_pipeline/fft_analysis_pipeline_particles2SNR.py`
  - Computes per-particle `snr_db` from peak-bin energy over the mean energy of
    the lowest-energy FFT windows.
  - Uses particles2SNR-windowed sliding FFTs to find particles.
- `particles2SNR_pipeline/run_dataset.py`
  - Processes `2um`, `4um`, `10um`, and `yeast` folders.
  - Exports `dataset_results.json`.
- `particles2SNR_pipeline/detect_saturation.py`
  - Detects saturated files using flat derivative regions after bandpass
    filtering.
  - Must evolve toward interval-level reporting.
- `P0/models/conv1d_gap.py`
  - Conv1DGAP classifier family for accuracy-vs-SNR experiments.
- `P1/generate_long_sequence_dataset.py`
  - Builds long sequences from labeled segments and noise padding at joins.
  - Correct place to inject saturation/unsafe-region handling.
- `P1/detseg/train_detection.py`
  - Detection training/evaluation entrypoint.

## Implementation Waves

### Wave 1 - Baseline SNR And Noise Audit

- Extend particles2SNR dataset output with table-friendly exports:
  - `filename`, `class`, `signal_idx`, `particle_idx`
  - `frequency`, `P0`, `t0`, `tau`, `phi`, `energy`, `snr_db`
  - `noise_floor`, `noise_floor_N`, `snr_method`
  - `source_window_idx`, `source_window_center`, `source_window_energy`
- Add per-file noise summaries:
  - raw mean/std/RMS/kurtosis
  - filtered mean/std/RMS/kurtosis
  - in-band energy ratio
  - spectral flatness
- Export:
  - `particles2SNR_pipeline/output/snr_particles.csv`
  - `particles2SNR_pipeline/output/noise_by_file.csv`
  - `particles2SNR_pipeline/output/noise_by_class.csv`

### Wave 2 - Class-Wise Noise And SNR Figures

- Generate SNR histograms by class.
- Generate SNR box/violin plots with mean and standard deviation.
- Generate per-class raw/filtered noise std plots.
- Generate PSD overlays and in-band energy plots.
- Check distribution shape using normality tests where sample count is large
  enough.
- Compare classes with ANOVA when assumptions are reasonable, otherwise use
  Kruskal-Wallis and pairwise comparisons.
- Report whether `2um`, `4um`, and `10um` can share one noise model or require
  class-aware SNR normalization.

### Wave 3 - Conv1DGAP Accuracy As Function Of SNR

- Map evaluated samples or events to particles2SNR-derived SNR values.
- Evaluate Conv1DGAP predictions in SNR bins.
- Report accuracy, macro-F1, and per-class recall per bin.
- Plot accuracy vs SNR with confidence interval or standard deviation.
- Smooth the curve and estimate its derivative.
- Select the knee where marginal accuracy gain drops sharply.
- Save:
  - `P0/results/snr_accuracy/conv1dgap_accuracy_by_snr.csv`
  - `P0/results/snr_accuracy/conv1dgap_accuracy_by_snr.pdf`
  - recommended `unknown_snr_threshold_db`

### Wave 4 - Saturation Interval Detection And Cleaning

- Refactor saturation detection so it returns all flat derivative intervals:
  - `start_sample`, `end_sample`, `duration_samples`
  - `fmin`, `fmax`, `min_flat`, `zero_derivative_threshold`
- Preserve the old saturated-file summary.
- Add `particles2SNR_pipeline/output/saturation_intervals.csv` and
  `particles2SNR_pipeline/output/saturation_summary.json`.
- Default behavior must be non-destructive.
- Cleaning policy:
  - Use masking/replacement when fixed signal length must be preserved.
  - Use deletion only in flows that can safely remap labels.
  - Never mutate source `.npy` files in place.
- Particle preservation rule:
  - Keep a `pre_event_guard_samples` margin around saturation boundaries.
  - Drop and record labels that overlap an unsafe interval.

### Wave 5 - P1 Dataset Integration

- Add optional saturation management to `P1/generate_long_sequence_dataset.py`.
- Detect unsafe intervals in source segments before long-sequence writing.
- Mark join/padding/filtering boundary regions as unsafe.
- Drop labels overlapping unsafe intervals.
- Replace unsafe samples with safe laser-noise chunks or exclude the source
  segment from sampling.
- Write metadata to `dataset.yaml`:
  - `generation_params.saturation_management.enabled`
  - `method`
  - `min_flat`
  - `zero_derivative_threshold`
  - `pre_event_guard_samples`
  - `join_guard_samples`
  - `audit_results.saturation.removed_intervals`
  - `audit_results.saturation.dropped_events`
- Extend the P1 dataset audit to fail strict mode when retained labels overlap
  saturation or join-unsafe regions.

## Acceptance Criteria

- particles2SNR analysis exports class-wise SNR and noise tables without spreadsheet
  work.
- The noise report states whether class noise distributions differ and gives
  the measured reason.
- SNR plots include mean, standard deviation, and distribution-shape evidence.
- Conv1DGAP accuracy-vs-SNR produces a numeric `unknown` threshold.
- Saturation detection reports interval boundaries.
- P1 generated datasets can prove no retained label overlaps saturation or
  join-unsafe intervals.
- Source datasets remain untouched unless an explicit destructive operation is
  requested.

## Implementation Status

Updated: 2026-05-22

- Wave 1 is implemented in `particles2SNR_pipeline/run_dataset.py`.
  - The code exports `dataset_results.json`, `snr_particles.csv`,
    `noise_by_file.csv`, and `noise_by_class.csv`.
  - Full project outputs still need to be regenerated when the target dataset
    and runtime budget are confirmed.
- Wave 2 is implemented as a downstream report script:
  - `particles2SNR_pipeline/snr_noise_report.py`
  - Produces class-wise SNR/noise plots, normality checks, overall class
    comparisons, pairwise comparisons, JSON, Markdown, and CSV outputs.
- Wave 3 has an offline evaluation tool:
  - `P0/scripts/conv1dgap_accuracy_vs_snr.py`
  - Consumes Conv1DGAP prediction CSVs and particles2SNR SNR CSVs, then emits
    `conv1dgap_accuracy_by_snr.csv`, `.json`, `.pdf`, and a candidate
    `unknown_snr_threshold_db` when enough SNR bins exist.
  - `P0/scripts/preflight_conv1dgap_snr.py` checks checkpoint/data alignment
    before the SNR threshold is interpreted: class folders, raw signal length,
    recommended preprocessing, model head size, strict-compatible checkpoint
    keys, and benchmark run metadata when available.
  - It does not launch training; long Conv1DGAP runs should be prepared and
    launched separately after smoke validation.
- Wave 4 interval reporting exists in `particles2SNR_pipeline/detect_saturation.py`.
  Non-destructive cleaning exists in `particles2SNR_pipeline/saturation_cleaning.py`.
  Source `.npy` files are not mutated; derived copies and manifests are written
  under the requested output directory.
- Wave 5 has an opt-in P1 integration:
  - `P1/generate_long_sequence_dataset.py --saturation-management`
  - Detects unsafe source-segment intervals, drops labels overlapping unsafe
    intervals, optionally replaces/masks/keeps unsafe samples, writes
    `saturation_audit.csv`, and records saturation metadata in `dataset.yaml`.
  - Default behavior is unchanged when the flag is not provided.

## Reproducible Smoke Checks

These checks use derived `/tmp` inputs only.

```bash
python3 particles2SNR_pipeline/tests/test_snr_saturation_tools.py
```

Expected result: 10 unit tests pass. The tests cover interval merge/expansion,
label dropping on unsafe intervals, non-mutating cleaning policies, SNR
threshold estimation, SNR join by filename, and P1 saturation-management label
dropping.

Bounded particles2SNR report:

```bash
P0/venv/bin/python particles2SNR_pipeline/run_dataset.py \
  --dataset-dir /tmp/particles2SNR_smoke_3x \
  --output-dir /tmp/particles2SNR_smoke_3x_out \
  --device cpu

python3 particles2SNR_pipeline/snr_noise_report.py \
  --input-dir /tmp/particles2SNR_smoke_3x_out \
  --output-dir /tmp/particles2SNR_smoke_3x_report
```

P1 saturation overlap validation:

```bash
python3 P1/generate_long_sequence_dataset.py \
  --source-dataset /tmp/p1_sat_smoke_source \
  --output /tmp/p1_sat_overlap_out \
  --noise-dir P0/data/Noise \
  --nseq 1 \
  --n-groups-train 1 \
  --n-groups-val 1 \
  --n-groups-test 1 \
  --max-perms 1 \
  --saturation-management \
  --saturation-policy keep \
  --saturation-min-flat 50 \
  --noise-pad 32 \
  --join-crossfade 32
```

Expected metadata in `dataset.yaml`:

- `generation_params.saturation_management.enabled: true`
- `audit_results.saturation.removed_intervals`
- `audit_results.saturation.dropped_events`
- `audit_results.saturation.source_segments_dropped`

P0 Conv1DGAP SNR smoke:

```bash
P0/venv/bin/python P0/scripts/preflight_conv1dgap_snr.py \
  --checkpoint /tmp/conv1dgap_smoke.pth \
  --data-dir /tmp/p0_snr_eval_smoke \
  --snr-csv /tmp/particles2SNR_smoke_out/snr_particles.csv \
  --output-json /tmp/p0_snr_eval_out/preflight.json

P0/venv/bin/python P0/scripts/conv1dgap_accuracy_vs_snr.py \
  --checkpoint /tmp/conv1dgap_smoke.pth \
  --data-dir /tmp/p0_snr_eval_smoke \
  --snr-csv /tmp/particles2SNR_smoke_out/snr_particles.csv \
  --output-dir /tmp/p0_snr_eval_out \
  --max-samples 3 \
  --bins 3 \
  --class-names 2um,4um,10um \
  --input-length 625 \
  --preprocess bandpass-decimate \
  --decimate 4 \
  --device cpu
```

## Current Bounded Validation Evidence

A derived end-to-end validation was run under
`/tmp/codex_019e503a_e2e_R0qoC0` on 45 symlinked real `.npy` files
(`15` per class from `particle_detector/test`). Source files were not mutated.

Observed artifacts:

- particles2SNR processed `45` signals and produced `565` particle SNR rows.
- The SNR/noise report produced four PDFs and class/statistical JSON outputs.
- Saturation scan found `2` saturated files, both represented as interval rows;
  cleaning wrote a derived copy with `source_files_untouched: true`.
- Conv1DGAP checkpoint sweep over 12 strict-compatible `Conv1DGAP-L`
  checkpoints selected `Conv1DGAP-L-dataset-tier3-seed42`.
- Best bounded accuracy-vs-SNR result was `accuracy=0.40`,
  `macro_f1=0.3184`, and mechanical threshold
  `unknown_snr_threshold_db=-12.0764`.
- The preflight status for that best checkpoint is `warn`, not `ok`, because
  the checkpoint benchmark was trained with P0 `RAW_SIGNAL_LENGTH=2500`, while
  the bounded real subset has raw length `16384`; after decimation the data is
  center-cropped/padded to the recommended `input_length=625`.

Interpretation: the pipeline is mature enough to generate reproducible
artifacts, but the current Conv1DGAP threshold is only a pipeline validation.
It should not be used as the final unknown-event SNR limit until the evaluated
checkpoint is trained or selected for the same raw-length/preprocessing domain.

### Domain-Aligned P0 Check

A second bounded validation was run on a derived subset from
`P0/data/dataset/test` with `45` files per class (`135` files total). This
domain matches the benchmark checkpoints and therefore separates pipeline
validity from the `particle_detector/test` domain shift.

Artifacts were written under `/tmp/codex_019e503a_p0domain_*`.

- particles2SNR processed all `135` signals after adapting the FFT window from
  `4096` to `2048` for `2500`-sample signals.
- `snr_particles.csv` contains `128` detected particle rows.
- Preflight status is `ok` for both evaluated checkpoints:
  - `Conv1DGAP-L-dataset-tier1-seed123`
  - `Conv1DGAP-L-dataset-tier3-seed42`
- Accuracy-vs-SNR results:
  - tier1 seed123: `accuracy=0.9672`, threshold `-5.1921 dB`
  - tier3 seed42: `accuracy=0.9344`, threshold `-4.6957 dB`

Interpretation: the accuracy-vs-SNR implementation is functional and
scientifically interpretable when checkpoint and data domain are aligned. The
previous `0.40` accuracy on `particle_detector/test` is therefore a domain
mismatch warning, not an accuracy-vs-SNR pipeline failure.

### Particle-Detector 16384 Checkpoint Search

Existing P0 kernel/length sweep checkpoints were audited to avoid launching a
new long training job unnecessarily. The `kernel_length_decim_sweep_3fam`
outputs contain `Conv1DGAP-L` checkpoints trained with `native_length=16384`.

Bounded evaluation on the same 45-file `particle_detector/test` subset found:

- `Conv1DGAP-L-k3-L16384-decim-dataset_doublet-tier1-seed42`:
  `accuracy=0.8444`
- `Conv1DGAP-L-k9-L16384-decim-dataset_doublet-tier1-seed42`:
  `accuracy=0.8667`
- `Conv1DGAP-L-k49-L16384-decim-dataset_doublet-tier1-seed42`:
  `accuracy=0.8889`, `macro_f1=0.8852`,
  `unknown_snr_threshold_db=-4.1792`

All three checkpoints pass `preflight_conv1dgap_snr.py` with status `ok` on
the bounded particle-detector subset. The best current real-domain candidate is
therefore `Conv1DGAP-L-k49-L16384-decim-dataset_doublet-tier1-seed42`.

Interpretation: a real-domain bounded threshold candidate now exists. It is
stronger than a smoke test, but still must be expanded beyond 45 files before
being frozen as the final unknown-event SNR threshold.

### Expanded 900-Signal Real-Domain Stability Check

The particle-detector validation was expanded to a deterministic derived
subset with `300` symlinked files per class (`900` total). Artifacts were
written under `/tmp/codex_019e503a_real300`; source files were not modified.

- particles2SNR processed all `900` signals.
- `snr_particles.csv` contains `10449` detected particle rows.
- Preflight for
  `Conv1DGAP-L-k49-L16384-decim-dataset_doublet-tier1-seed42` is `ok`.
- Accuracy-vs-SNR joined `898` files with SNR and produced:
  - `accuracy=0.8976`
  - candidate `unknown_snr_threshold_db=-6.4800`
- Compared with the earlier 45-file subset:
  - accuracy changed from `0.8889` to `0.8976`
  - threshold shifted from `-4.1792 dB` to `-6.4800 dB`
- Saturation scan found `91/900` saturated files and `96` intervals, all in
  `10um`.

Interpretation: accuracy is stable on the larger subset, while the derivative
threshold shifts lower because the SNR distribution is broader. The current
bounded real-domain threshold candidate is therefore `-6.4800 dB`, but final
publication/use should either run the full held-out set or define a fixed
larger evaluation set and decide whether saturated `10um` intervals are
excluded, masked, or cleaned before threshold selection.

### Saturation-Aware Threshold Sensitivity

The 900-signal predictions were post-filtered without rerunning inference:
files with any interval in `saturation_intervals.csv` were excluded from the
prediction CSV and the SNR curve was recomputed.

- Full 900 run:
  - rows with SNR: `898`
  - accuracy: `0.8976`
  - threshold: `-6.4800 dB`
- Excluding saturated files:
  - saturated files excluded: `91`
  - rows with SNR: `808`
  - accuracy: `0.8861`
  - threshold: `-7.4304 dB`
- Saturated-only subset:
  - rows with SNR: `90`
  - accuracy: `1.0000`
  - all rows are `10um`

Interpretation: saturation materially changes threshold selection because the
saturated files are concentrated in one class and are classified correctly. The
final unknown threshold must be selected after applying the same saturation
policy that production/P1 will use. For conservative unknown gating, use the
no-saturation candidate `-7.4304 dB` unless saturated intervals are cleaned and
the curve is revalidated.

### Replace-Clean Saturation Policy Check

The third policy was tested on the same 900-signal derived subset by creating a
non-destructive cleaned copy under
`/tmp/codex_019e503a_real300_clean_replace`. The command used
`saturation_cleaning.py --policy replace` with the same detection parameters as
the original saturation scan.

- Cleaning input:
  - files seen: `900`
  - files with saturation before cleaning: `91`
  - intervals replaced: `96`
  - source files untouched: `true`
- Post-clean saturation scan:
  - saturated files: `0/900`
  - intervals: `0`
- particles2SNR was rerun on the cleaned signals and processed all `900` files.
- Accuracy-vs-SNR with the same 16384/k49 checkpoint produced:
  - rows with SNR: `899`
  - accuracy: `0.8977`
  - macro-F1: `0.8971`
  - candidate `unknown_snr_threshold_db=-4.8144`

Policy comparison on the same expanded subset:

| Policy | Rows | Accuracy | Macro-F1 | Threshold |
| --- | ---: | ---: | ---: | ---: |
| Keep/full | `898` | `0.8976` | see JSON | `-6.4800 dB` |
| Exclude saturated files | `808` | `0.8861` | see JSON | `-7.4304 dB` |
| Replace-clean intervals | `899` | `0.8977` | `0.8971` | `-4.8144 dB` |

Interpretation: `replace` removes the flat saturation intervals and preserves
nearly all files, but it also shifts the derivative-based threshold upward by
`+1.6656 dB` versus keep/full and by `+2.6160 dB` versus exclude. The current
recommendation is therefore:

- use `replace` when the goal is signal recovery and fixed-length model input;
- use `exclude saturated files` for conservative threshold selection until the
  P1 long-sequence label/window remapping has been validated on real outputs;
- do not freeze a production `unknown` threshold from the unfiltered keep/full
  curve when saturation is present.

Comparison artifacts:

- `/tmp/codex_019e503a_real300_clean_replace/saturation_policy_comparison.json`
- `/tmp/codex_019e503a_real300_clean_replace/saturation_policy_comparison.md`

### P1 Long-Sequence Saturation Policy Validation

A controlled P1 fixture was built under
`/tmp/codex_019e503a_p1_real_sat_fixture_source` from real 16384-sample
particle files. It contains `27` copied source segments across train/val/test.
Three `10um` sources include controlled labels around real detected saturation
intervals, so the generator must either drop unsafe labels or drop the whole
source.

P1 generation was run with `nseq=3`, one group per split, one permutation per
group, `noise_pad=300`, and `--saturation-management` for three policies:

| Policy | Unsafe intervals | Dropped events | Dropped sources | Saturation audit | Long audit |
| --- | ---: | ---: | ---: | --- | --- |
| `replace` | `6` | `3` | `0` | pass, `0` overlaps | pass, `0` label errors, `0` interior mismatches |
| `keep` | `6` | `3` | `0` | pass, `0` overlaps | pass, `0` label errors, `0` interior mismatches |
| `drop-source` | `6` | `9` | `6` | pass, `0` overlaps | pass, `0` label errors, `0` interior mismatches |

During this check, the generic long-sequence audit initially failed for
`replace` and `keep` because it reconstructed labels from the raw source labels
without accounting for labels dropped by saturation management, and because it
treated replaced unsafe intervals as source-interior mismatches. The audit was
made saturation-aware by reading `saturation_audit.csv`; it now removes
expected labels that overlap unsafe intervals and ignores interior deltas inside
recorded unsafe intervals while still checking all safe samples.

Interpretation: for P1 generation, prefer `replace` when retaining data volume
matters. It removes unsafe samples, drops only labels that overlap unsafe
intervals, and preserves source segments. Use `drop-source` for conservative
ablations or when synthetic replacement noise is not acceptable. Avoid
production `keep`: labels are safe, but unsafe waveform samples remain in the
generated long sequence.

Validation artifacts:

- `/tmp/codex_019e503a_p1_policy_validation/p1_saturation_policy_validation.json`
- `/tmp/codex_019e503a_p1_policy_validation/p1_saturation_policy_validation.md`
- `/tmp/codex_019e503a_p1_long_replace`
- `/tmp/codex_019e503a_p1_long_keep`
- `/tmp/codex_019e503a_p1_long_drop_source`

### P1 Replace Validation On `data/yolo/canonical/yolo_dataset_v3`

The controlled fixture was followed by a bounded validation directly from
`P1/data/yolo/canonical/yolo_dataset_v3`, written to
`/tmp/codex_019e503a_p1_long_replace_v3_bounded`. The run used
`--saturation-management --saturation-policy replace`, `nseq=4`, `3` groups per
split, and `max_perms=2`.

- Source segments scanned:
  - train: `1439`
  - val: `308`
  - test: `308`
- Long sequences written:
  - train: `6`
  - val: `6`
  - test: `6`
- Saturation management:
  - unsafe intervals replaced: `164`
  - dropped events: `0`
  - dropped source segments: `0`
- Strict audits:
  - `audit_saturation_artifacts.py`: pass, `76` labels checked, `148` unsafe
    intervals mapped, `0` overlaps, `0` counter mismatches
  - `audit_long_sequence.py`: pass, `0` label reconstruction errors, `0`
    interior mismatches

Interpretation: the `replace` recommendation now holds outside the controlled
fixture. On the bounded `data/yolo/canonical/yolo_dataset_v3` validation, saturation replacement
does not remove labels or source segments and remains compatible with the
saturation-aware long-sequence audit.

Artifacts:

- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_bounded_validation.json`
- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_bounded_validation.md`
- `/tmp/codex_019e503a_p1_long_replace_v3_bounded`

### P1 SNR Threshold Transfer Status

The bounded P1 `replace` dataset now has event-level SNR mapping support via
`P1/detseg/map_long_sequence_snr.py`. The mapper reads `dataset.yaml`,
`manifest.csv`, long labels, and optional `saturation_audit.csv`, reconstructs
source provenance for each retained event, and writes a per-event CSV.

Smoke result on `/tmp/codex_019e503a_p1_long_replace_v3_bounded`:

- events mapped: `76`
- unmatched events: `0`
- class counts: `2um=20`, `4um=30`, `10um=26`
- finite local SNR values: `76`
- local SNR dB mean/std/min/max: `1.5689 / 6.2186 / -12.8966 / 16.0779`

This local SNR uses generated long-sequence samples:
`20 * log10(max(abs(event_samples)) / rms(non_event_samples))`, with label
regions excluded from the noise pool. It is a transfer/feasibility bridge, not
a replacement for the particles2SNR particle fitter.

Prediction status: no existing prediction dump was found for this exact
derived `replace` dataset. P1 checkpoints exist under outputs such as
`P1/detseg_output_wave8_postbandpass_50ep` and
`P1/detseg_output_decim_long`, but a bounded inference/export step is still
needed to produce per-event predictions on this dataset before computing a
final P1 accuracy-vs-SNR threshold.

Required next artifact for final thresholding:

```text
split,long_id,pred_class,score,left,right,matched_gt_line,match_iou
```

Then join predictions to:

- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_event_snr.csv`

Feasibility artifacts:

- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_event_snr.csv`
- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_event_snr_summary.json`
- `/tmp/codex_019e503a_p1_policy_validation/p1_snr_threshold_transfer_feasibility.json`
- `/tmp/codex_019e503a_p1_policy_validation/p1_snr_threshold_transfer_feasibility.md`

### P1 Prediction-vs-SNR Smoke

`P1/detseg/export_predictions.py` now exports YOLO detector predictions from a
checkpoint into a CSV that can be joined to the event SNR table. The CSV
contains:

```text
split,long_id,pred_class,score,left,right,matched_gt_line,match_iou
```

`P1/detseg/predictions_vs_snr.py` joins this prediction CSV with
`p1_replace_v3_event_snr.csv` and reports recall/precision by SNR bin.

Two bounded CPU smoke runs were executed on
`/tmp/codex_019e503a_p1_long_replace_v3_bounded`:

| Run | Predictions | TP | FP | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| `conv1d_gap_wave8_postbandpass_D1` | `439` | `8` | `431` | `0.1053` | `0.0182` |
| `conv1d_gap_decim_long_D16` | `120` | `46` | `74` | `0.6053` | `0.3833` |

The D16 checkpoint is more compatible for this bounded dataset. Its recall by
local SNR bin:

| SNR bin | Events | TP | Recall |
| ---: | ---: | ---: | ---: |
| `[-12.8966, -9.2748]` | `2` | `0` | `0.0000` |
| `[-9.2748, -5.6530]` | `8` | `2` | `0.2500` |
| `[-5.6530, -2.0312]` | `8` | `4` | `0.5000` |
| `[-2.0312, 1.5906]` | `24` | `16` | `0.6667` |
| `[1.5906, 5.2124]` | `8` | `6` | `0.7500` |
| `[5.2124, 8.8343]` | `16` | `12` | `0.7500` |
| `[8.8343, 12.4561]` | `8` | `4` | `0.5000` |
| `[12.4561, 16.0779]` | `2` | `2` | `1.0000` |

Interpretation: the P1 prediction/export/SNR join pipeline is functional. This
is not yet a final unknown threshold because the bounded dataset contains only
`76` events and uses local long-sequence SNR rather than particles2SNR-fitted event
SNR. It does prove that the final P1 threshold can now be computed once a
larger replace-generated validation set and selected checkpoint are fixed.

Artifacts:

- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_all_predictions_decimD16.csv`
- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_predictions_vs_snr_decimD16.json`
- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_predictions_vs_snr_decimD16.md`
- `/tmp/codex_019e503a_p1_policy_validation/p1_prediction_snr_smoke_comparison.json`
- `/tmp/codex_019e503a_p1_policy_validation/p1_prediction_snr_smoke_comparison.md`

### P1 Expanded Prediction-vs-SNR Validation

A larger bounded `replace` dataset was generated from
`P1/data/yolo/canonical/yolo_dataset_v3` at
`/tmp/codex_019e503a_p1_long_replace_v3_15g2p` with `15` groups per split and
`max_perms=2`.

- Long sequences:
  - train: `30`
  - val: `30`
  - test: `30`
- Events:
  - train: `136`
  - val: `136`
  - test: `146`
  - total: `418`
- Saturation management:
  - unsafe intervals replaced: `164`
  - dropped events: `0`
  - dropped sources: `0`
- Strict audits:
  - saturation artifact audit: pass, `418` labels checked, `750` unsafe
    intervals mapped, `0` overlaps
  - long-sequence audit: pass, `0` label errors, `0` interior mismatches
- Event SNR mapping:
  - events mapped: `418`
  - unmatched events: `0`
  - local SNR dB mean/std/min/max:
    `0.2329 / 6.0413 / -14.8899 / 18.1143`

Prediction-vs-SNR with
`P1/detseg_output_decim_long/conv1d_gap-yolo-D16-seed42-run42_best.pth`:

- predictions: `681`
- true positives: `237`
- false positives: `444`
- recall: `0.5670`
- precision: `0.3480`

Expanded recall by local SNR bin:

| SNR bin | Events | TP | Recall |
| ---: | ---: | ---: | ---: |
| `[-14.8899, -11.5895]` | `10` | `2` | `0.2000` |
| `[-11.5895, -8.2891]` | `16` | `4` | `0.2500` |
| `[-8.2891, -4.9886]` | `62` | `30` | `0.4839` |
| `[-4.9886, -1.6882]` | `76` | `41` | `0.5395` |
| `[-1.6882, 1.6122]` | `92` | `67` | `0.7283` |
| `[1.6122, 4.9126]` | `65` | `34` | `0.5231` |
| `[4.9126, 8.2130]` | `47` | `29` | `0.6170` |
| `[8.2130, 11.5134]` | `44` | `28` | `0.6364` |
| `[11.5134, 14.8139]` | `2` | `0` | `0.0000` |
| `[14.8139, 18.1143]` | `4` | `2` | `0.5000` |

Interpretation: the P1 replace prediction-vs-SNR pipeline is now validated on
`418` events. The first expanded bin with recall >= `0.5` starts around
`-4.99 dB`, so `about -5 dB` local long-sequence SNR is a bounded candidate
region for recall >= `0.5`. It is still not a final `unknown` threshold because
the curve is not monotonic at high SNR and uses local long-sequence SNR rather
than particles2SNR-fitted event SNR.

Bootstrap robustness was added with `1000` event resamples per SNR bin and a
score-threshold sweep over `0.3`, `0.5`, and `0.7` without rerunning inference.

- Overall precision at score threshold `0.3`: `0.3480`
- Overall recall at score threshold `0.3`: `0.5670`
- First bin with recall >= `0.5`:
  - score threshold `0.3`: `[-4.9886, -1.6882]`
  - score threshold `0.5`: `[-4.9886, -1.6882]`
  - score threshold `0.7`: `[-4.9886, -1.6882]`
- Bootstrap 95% CI around the transition:
  - `[-8.2891, -4.9886]`: recall `0.4839`, CI `[0.3548, 0.6129]`
  - `[-4.9886, -1.6882]`: recall `0.5395`, CI `[0.4211, 0.6447]`

Robustness interpretation: the candidate region near `-5 dB` is stable across
the tested score thresholds, but the confidence intervals around the transition
overlap `0.5`, and high-SNR bins remain sparse. Keep `~ -5 dB` as an
experimental local-SNR candidate, not a production `unknown` threshold.

Artifacts:

- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_15g2p_event_snr.csv`
- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_15g2p_predictions_decimD16.csv`
- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_15g2p_predictions_vs_snr.json`
- `/tmp/codex_019e503a_p1_policy_validation/p1_replace_v3_15g2p_predictions_vs_snr.md`
- `/tmp/codex_019e503a_p1_policy_validation/p1_prediction_snr_expanded_stability.json`
- `/tmp/codex_019e503a_p1_policy_validation/p1_prediction_snr_expanded_stability.md`

### P1 Full-But-Bounded R1 D16 Correction

The R1 wave doubled the bounded P1 replace validation to `30` groups per split
and `max_perms=2`, producing `180` long sequences and `844` events. Strict
saturation and long-sequence audits passed:

- saturation artifact audit: `844` labels checked, `1510` unsafe intervals
  checked, `0` overlaps
- long-sequence audit: pass, `0` label errors, `0` interior mismatches
- event SNR mapping: `844` events, `0` unmatched, SNR range
  `-14.8899..22.6398 dB`

An initial R1 D16 export produced `0` true positives because it was run with an
incompatible runtime pair: `decim_factor=1` and `final_stride=16`. The
checkpoint name `conv1d_gap-yolo-D16-seed42-run42_best.pth` is a decimated
checkpoint and must be exported with:

```bash
--decim-factor 16 --final-stride 32
```

`P1/detseg/export_predictions.py` now preflights this class of mistake. If a
checkpoint filename contains `D16` but runtime arguments do not use
`--decim-factor 16`, or if the project decimated YOLO checkpoint is exported
with a non-`32` final stride, the script fails before inference. Use
`--allow-checkpoint-parameter-mismatch` only for deliberate compatibility
experiments.

After rerunning R1 with the corrected D16 parameters:

- predictions: `1336`
- true positives: `460`
- false positives: `876`
- recall: `0.5450`
- precision: `0.3443`

Corrected R1 score-threshold sweep:

- score threshold `0.3`: first recall >= `0.5` bin
  `[-7.3839, -3.6310] dB`
- score threshold `0.5`: first recall >= `0.5` bin
  `[-7.3839, -3.6310] dB`
- score threshold `0.7`: first recall >= `0.5` bin
  `[-3.6310, 0.1220] dB`

Interpretation: R1 validates the P1 replace + D16 prediction-vs-SNR path at
`844` events after correcting the inference parameters. The P1 threshold is
still a bounded candidate, not a production threshold, because the recall curve
is non-monotone and class-composition dependent.

Artifacts:

- `/tmp/codex_019e503a_p1_policy_validation/full_but_bounded_R1_results.md`
- `/tmp/codex_019e503a_p1_policy_validation/full_but_bounded_R1_p1_d16_diagnostic.md`
- `/tmp/codex_019e503a_fullbounded_R1_VQHzN8/p1_reports/predictions_decimD16_corrected.csv`
- `/tmp/codex_019e503a_fullbounded_R1_VQHzN8/p1_reports/predictions_vs_snr_corrected.json`

## Full-But-Bounded Run Plan

This plan prepares a complete reproducible pass without launching a long
training job by accident. All outputs are derived artifacts; source datasets
remain untouched.

### 1. particles2SNR Dataset Pass

Use the project venv because the system `python3` may not have `torch`.

```bash
P0/venv/bin/python particles2SNR_pipeline/run_dataset.py \
  --dataset-dir particle_detector/test \
  --output-dir particles2SNR_pipeline/output/full_particle_test \
  --device cpu
```

Expected outputs:

- `dataset_results.json`
- `snr_particles.csv`
- `noise_by_file.csv`
- `noise_by_class.csv`

### 2. SNR/Noise Statistical Report

```bash
python3 particles2SNR_pipeline/snr_noise_report.py \
  --input-dir particles2SNR_pipeline/output/full_particle_test \
  --output-dir particles2SNR_pipeline/output/full_particle_test/snr_noise_report
```

Expected outputs include `snr_noise_report.json`, `snr_noise_report.md`,
`pairwise_comparisons.csv`, and the SNR/noise PDFs.

### 3. Saturation Scan Or Derived Cleaning

Interval-only scan:

```bash
python3 particles2SNR_pipeline/detect_saturation.py particle_detector/test \
  --intervals-csv particles2SNR_pipeline/output/full_particle_test/saturation_intervals.csv \
  --summary-json particles2SNR_pipeline/output/full_particle_test/saturation_summary.json
```

Derived cleaned copy:

```bash
python3 particles2SNR_pipeline/saturation_cleaning.py particle_detector/test \
  --output-dir particles2SNR_pipeline/output/full_particle_test/cleaned_copy \
  --noise-dir P0/data/Noise \
  --policy replace \
  --guard-before 300 \
  --guard-after 300
```

### 4. P1 Long Dataset With Saturation Management

Use a new output directory to avoid overwriting existing datasets.

```bash
python3 P1/scripts/datasets/generate_long_sequence_dataset.py \
  --source-dataset P1/data/yolo/canonical/yolo_dataset_v3 \
  --output P1/data/yolo/long_sequence/yolo_dataset_long_saturation_managed \
  --noise-dir P0/data/Noise \
  --saturation-management \
  --saturation-policy replace \
  --saturation-guard-before 300 \
  --saturation-guard-after 300 \
  --n-groups-train 100 \
  --n-groups-val 30 \
  --n-groups-test 30
```

Then audit retained labels:

```bash
python3 P1/detseg/audit_saturation_artifacts.py \
  P1/data/yolo/long_sequence/yolo_dataset_long_saturation_managed \
  --output-json P1/data/yolo/long_sequence/yolo_dataset_long_saturation_managed/saturation_post_audit.json \
  --strict
```

### 5. Conv1DGAP Accuracy As Function Of SNR

If predictions already exist:

```bash
python3 P0/scripts/conv1dgap_accuracy_vs_snr.py \
  --predictions-csv P0/results/snr_accuracy/conv1dgap_predictions.csv \
  --snr-csv particles2SNR_pipeline/output/full_particle_test/snr_particles.csv \
  --output-dir P0/results/snr_accuracy \
  --bins 8
```

If only a checkpoint exists:

```bash
P0/venv/bin/python P0/scripts/preflight_conv1dgap_snr.py \
  --checkpoint P0/results/kernel_length_decim_sweep_3fam/checkpoints/Conv1DGAP-L-k49-L16384-decim-dataset_doublet-tier1-seed42/best_model.pth \
  --data-dir particle_detector/test \
  --snr-csv particles2SNR_pipeline/output/full_particle_test/snr_particles.csv \
  --output-json P0/results/snr_accuracy/preflight.json

P0/venv/bin/python P0/scripts/conv1dgap_accuracy_vs_snr.py \
  --checkpoint P0/results/kernel_length_decim_sweep_3fam/checkpoints/Conv1DGAP-L-k49-L16384-decim-dataset_doublet-tier1-seed42/best_model.pth \
  --data-dir particle_detector/test \
  --snr-csv particles2SNR_pipeline/output/full_particle_test/snr_particles.csv \
  --output-dir P0/results/snr_accuracy \
  --model-name Conv1DGAP-L \
  --kernel-size 49 \
  --class-names 2um,4um,10um \
  --input-length 16384 \
  --preprocess adaptive-bandpass \
  --device cpu \
  --bins 8
```

Use `--max-samples N` first for a bounded preflight before evaluating the full
class-folder dataset. Treat any generated `unknown_snr_threshold_db` as
scientific only when the preflight status is `ok` or all warnings have been
explicitly justified.
