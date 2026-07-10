# P1 Dataset Pipeline Audit

Date: 2026-05-06

Scope: existing P1 dataset artefacts only. No dataset was regenerated and no
training was run.

Audited datasets:

- `yolo_dataset`
- `yolo_dataset_v3`
- `yolo_dataset_long`
- `yolo_dataset_long_smoke`

Audit command environment: `../P0/venv/bin/python`.

## Executive Summary

The file-level integrity of the current datasets is mostly sound: all audited
signals have matching labels, all label rows are numeric and in bounds, all
signals have the expected length, and no NaN/Inf values were found.

The problems visible in visualization are therefore not classic file corruption.
They come from data transformations and distribution shifts:

1. `yolo_dataset` is poorly reproducible because `dataset.yaml` lacks
   `generation_params` and `audit_results`.
2. `yolo_dataset` YAML counts do not match the actual file counts for particle
   classes. `yolo_dataset_v3` counts do match.
3. The single-segment datasets mix classes with very different native amplitude
   scales. `10um` signals have much larger standard deviation and max amplitude
   than `2um`/`4um`.
4. Train split balancing adds augmented samples only to train. This is intended,
   but it makes train signal distributions differ from val/test.
5. `yolo_dataset_long` preserves labels and segment interiors correctly, but
   it creates large discontinuities at joins by replacing segment edges with
   laser-noise padding and concatenating heterogeneous source signals.
6. The long-sequence datasets show high block-RMS modulation by construction.
   For `yolo_dataset_long`, median block-RMS CV is around `3.0`, versus
   `0.4-0.7` in most single-segment particle classes.
7. Historical decimation runs before the chunked decimation fix filtered the
   entire 65k concatenated sequence with a global FFT transform. That can spread
   join discontinuities across the decimated signal. New runs should store and
   use `decim_segment_length=16384`.

## Pipeline Trace

### `generate_yolo_dataset.py`

This script builds the 16,384-sample YOLO-format datasets.

For particle classes:

- Loads raw `.npy` signals from the class folders in P0/P1.
- Detects events with one of three detectors:
  - `v1`: broadband bandpass, FFT Doppler peak, narrow bandpass, Hilbert
    envelope, global Gaussian fit, optional residual/doublet check.
  - `v2`: same basic bandpass/envelope path, then smoothed-envelope peak
    detection and local Gaussian validation.
  - `v3`: broadband bandpass, Doppler/STFT power trace, candidate detection,
    narrow Hilbert-envelope tracking gate.
- Writes accepted raw signals unchanged to `signals/*.npy`.
- Writes normalized YOLO labels as `class_id center width`.
- Writes rejected cases to `rejection_log.csv`.

For noise/background:

- Loads `.npy` files from `../P0/data/Noise`.
- Optionally slices into fixed-size non-overlapping segments.
- Writes them with empty label files.

For splits and balancing:

- Performs stratified train/val/test split.
- Applies class balancing only to train.
- Augmentation uses mild amplitude scaling, additive Gaussian noise, or both.
- Augmented labels are not shifted because the event geometry is assumed
  unchanged.

Important integrity implication: train distributions can differ from val/test,
and labels depend on detector choices, not manual annotations.

### `enrich_dataset_v2_fixed2.py` And `compare_v2_v3.py`

These scripts are audit/enrichment utilities, not primary dataset generators.

- `enrich_dataset_v2_fixed2.py` retroactively enriches a dataset YAML with
  inferred generation metadata, tracking-ratio audit results, rejection
  breakdowns, and audit figures.
- `compare_v2_v3.py` compares detector versions on sampled raw signals.

Existing `docs/archive/experiments/compare_v2_v3_report.md` reports on 150 sampled signals:

| Class | v2 OK | v3 OK | Recall v3 vs v2 | IoU p50 | Delta center p50 |
|---|---:|---:|---:|---:|---:|
| 2um | 34 | 39 | 0.971 | 0.833 | 42 |
| 4um | 45 | 44 | 0.978 | 0.745 | 36 |
| 10um | 38 | 42 | 0.921 | 0.853 | 44 |
| total | 117 | 125 | 0.957 | 0.813 | 38 |

Important integrity implication: v3 is broadly consistent with v2 on sampled
events but not identical. It changes acceptance/rejection behavior and label
window placement.

### `generate_long_sequence_dataset.py`

This script builds long-sequence datasets from a source YOLO dataset.

For each split:

- Loads particle samples only from the source dataset.
- Excludes background/noise samples from the source pool.
- Draws groups of `nseq` distinct source segments.
- Applies edge noise padding to every source segment before permutation:
  - `yolo_dataset_long`: `noise_pad=300`
  - `yolo_dataset_long_smoke`: `noise_pad=200`
- Drops source events that overlap the padded edge regions.
- Expands each group into all permutations.
- Concatenates permuted padded segments.
- Rewrites labels into the long-sequence coordinate frame.
- Writes `manifest.csv` with long id, split, group id, permutation id, order,
  event count, and source files.

Important integrity implication: long-sequence labels and segment interiors can
be correct while the waveform still has visually large join artifacts, because
the boundaries deliberately splice independent laser-noise chunks and source
segments.

### Runtime Loading, Visualization, And Decimation

`YoloSignalDataset` applies:

- Optional runtime augmentation for train.
- Per-signal z-score normalization by default.
- Optional transform after normalization.

`AdaptiveBandpassDecimate` applies:

- FFT-domain bandpass filtering.
- Strided decimation.
- Optional chunk-wise filtering when `chunk_length` is set.

Important integrity implication: per-signal z-score normalization hides absolute
amplitude scale during training, but visualization with normalized signals can
still reveal block-level modulation and joins. Historical decimation that used
a global FFT on concatenated 65k signals can turn join discontinuities into
global ringing/leakage.

## Dataset Inventory And Structural Checks

All audited datasets passed the basic structural checks:

- `signals/*.npy` and `labels/*.txt` are one-to-one.
- No malformed label rows.
- No out-of-bound label centers or widths.
- No NaN/Inf in signal arrays.
- All audited arrays are `float64`.

| Dataset | Split files | Lengths | Generation params | Audit results |
|---|---:|---|---|---|
| `yolo_dataset` | train 1552, val 287, test 288 | 16384 | missing | missing |
| `yolo_dataset_v3` | train 1848, val 354, test 354 | 16384 | present | present |
| `yolo_dataset_long` | train 2400, val 720, test 720 | 65536 | present | missing |
| `yolo_dataset_long_smoke` | train 12, val 6, test 6 | 49152 | present | missing |

### YAML Count Mismatches

`yolo_dataset` has YAML/file-count mismatches for particle classes:

| Split | YAML counts | Actual file counts |
|---|---|---|
| train | 2um 429, 4um 429, 10um 429, background 213 | 2um 451, 4um 444, 10um 444, background 213 |
| val | 2um 57, 4um 92, 10um 83, background 46 | 2um 62, 4um 95, 10um 84, background 46 |
| test | 2um 56, 4um 92, 10um 84, background 46 | 2um 61, 4um 96, 10um 85, background 46 |

`yolo_dataset_v3` YAML counts match actual files exactly.

The likely cause is legacy generation/enrichment drift in `yolo_dataset`, not
missing files. The one-to-one file/label check passes.

## Signal Distribution Findings

Metrics:

- `std`: per-signal standard deviation.
- `maxabs`: max absolute sample value.
- `rmscv`: coefficient of variation of RMS across up to 16 equal time blocks.
  This is a simple modulation indicator.
- `ptr`: peak-to-RMS ratio.
- Robust outliers use median/MAD within each dataset split across all files.
  Counts are reported as `(rz>=3, rz>=5)`.

### `yolo_dataset`

| Split/Class | n | labels | wide labels >= 0.5 | std median | maxabs median | rmscv median | ptr median |
|---|---:|---:|---:|---:|---:|---:|---:|
| train 2um | 451 | 511 | 6 | 0.0957 | 0.383 | 0.392 | 3.35 |
| train 4um | 444 | 620 | 3 | 0.103 | 0.559 | 0.698 | 5.21 |
| train 10um | 444 | 486 | 1 | 0.894 | 2.31 | 0.606 | 1.94 |
| train background | 213 | 0 | 0 | 0.206 | 0.632 | 0.407 | 2.75 |
| val 2um | 62 | 70 | 2 | 0.0947 | 0.396 | 0.398 | 3.34 |
| val 4um | 95 | 134 | 0 | 0.0975 | 0.554 | 0.665 | 5.38 |
| val 10um | 84 | 90 | 0 | 0.865 | 1.99 | 0.563 | 1.83 |
| test 2um | 61 | 69 | 1 | 0.109 | 0.439 | 0.430 | 3.10 |
| test 4um | 96 | 140 | 1 | 0.106 | 0.562 | 0.705 | 5.20 |
| test 10um | 85 | 95 | 0 | 0.873 | 2.32 | 0.672 | 1.95 |

Robust outliers across all files:

| Split | std | mean | maxabs | rmscv | ptr |
|---|---:|---:|---:|---:|---:|
| train | 358/298 | 338/269 | 347/279 | 77/31 | 6/0 |
| val | 63/53 | 59/46 | 60/44 | 19/6 | 0/0 |
| test | 67/54 | 48/38 | 68/56 | 13/3 | 2/0 |

Interpretation:

- The large robust outlier counts for `std`, `mean`, and `maxabs` mostly reflect
  class-scale mixture, especially `10um` versus `2um`/`4um`, not necessarily
  corrupted files.
- `yolo_dataset` contains several very wide labels, including labels >= 0.5 of
  the signal length. This was already tracked by the generator audit logic.
- Missing generation params and audit results make this dataset hard to
  reproduce or defend.

### `yolo_dataset_v3`

| Split/Class | n | labels | wide labels >= 0.5 | std median | maxabs median | rmscv median | ptr median |
|---|---:|---:|---:|---:|---:|---:|---:|
| train 2um | 545 | 638 | 0 | 0.0957 | 0.383 | 0.395 | 3.10 |
| train 4um | 545 | 813 | 0 | 0.103 | 0.562 | 0.696 | 5.21 |
| train 10um | 545 | 591 | 0 | 0.895 | 2.28 | 0.586 | 1.94 |
| train background | 213 | 0 | 0 | 0.210 | 0.631 | 0.406 | 2.75 |
| val 2um | 117 | 133 | 0 | 0.107 | 0.406 | 0.403 | 3.10 |
| val 4um | 100 | 145 | 0 | 0.0996 | 0.554 | 0.671 | 5.23 |
| val 10um | 91 | 95 | 0 | 0.824 | 2.27 | 0.600 | 1.91 |
| test 2um | 116 | 135 | 0 | 0.101 | 0.393 | 0.393 | 3.07 |
| test 4um | 100 | 154 | 0 | 0.104 | 0.566 | 0.716 | 5.19 |
| test 10um | 92 | 95 | 0 | 0.951 | 2.33 | 0.646 | 1.90 |

Robust outliers across all files:

| Split | std | mean | maxabs | rmscv | ptr |
|---|---:|---:|---:|---:|---:|
| train | 427/349 | 379/292 | 414/318 | 84/35 | 13/0 |
| val | 78/65 | 60/48 | 78/60 | 21/7 | 4/0 |
| test | 75/65 | 67/56 | 75/64 | 18/6 | 0/0 |

Stored tracking audit in `dataset.yaml`:

| Class | Events | Tracking ratio p50 | Fraction pass ratio >= 1.5 | Duration p50 |
|---|---:|---:|---:|---:|
| 2um | 906 | 3.87 | 0.9989 | 1024 |
| 4um | 986 | 7.13 | 1.0000 | 768 |
| 10um | 651 | 8.69 | 1.0000 | 1024 |

Interpretation:

- v3 improves metadata and removes the very wide label problem observed in
  `yolo_dataset`.
- The high robust outlier counts again mainly reflect class-scale mixture.
- The tracking audit is strong: almost every label window tracks an elevated
  envelope region.

## Rejection Logs

| Dataset | Total rejection log entries | Top reasons |
|---|---:|---|
| `yolo_dataset` | 1424 | `peak_not_localized` 710, `gaussian_fit_failed` 299, `gaussian_too_broad` 274 |
| `yolo_dataset_v3` | 833 | `all_peaks_rejected` 747, `no_peaks_found` 70, `doppler_outside_band` 16 |

By class:

| Dataset | Class | Top rejection reasons |
|---|---|---|
| `yolo_dataset` | 2um | `peak_not_localized` 411, `gaussian_too_broad` 205, `gaussian_fit_failed` 181 |
| `yolo_dataset` | 4um | `peak_not_localized` 76, `gaussian_fit_failed` 22, `doublet_fit_failed` 20 |
| `yolo_dataset` | 10um | `peak_not_localized` 223, `gaussian_fit_failed` 96, `gaussian_too_broad` 52 |
| `yolo_dataset_v3` | 2um | `all_peaks_rejected` 401, `no_peaks_found` 17, `doppler_outside_band` 6 |
| `yolo_dataset_v3` | 4um | `all_peaks_rejected` 52, `no_peaks_found` 23 |
| `yolo_dataset_v3` | 10um | `all_peaks_rejected` 294, `no_peaks_found` 30, `doppler_outside_band` 10 |

Interpretation:

- v3 rejects fewer total samples than the legacy dataset pipeline.
- v3 rejection is mostly concentrated in `all_peaks_rejected`, which means
  candidates exist but fail validation gates.
- This is cleaner than the mixed legacy failure modes in `yolo_dataset`, but it
  also means label availability is strongly shaped by the v3 gate thresholds.

## Long-Sequence Integrity

### Structural And Reconstruction Checks

`yolo_dataset_long`:

- `manifest.csv` rows: 3840
- signal files: 3840
- segment length: 16384
- `nseq`: 4
- `noise_pad`: 300
- permutation count per group: min 24, max 24
- manifest/source/label reconstruction errors: none
- max reconstructed label delta: `4.99e-7`
- segment interior mismatches outside padded edges: 0

`yolo_dataset_long_smoke`:

- `manifest.csv` rows: 24
- signal files: 24
- segment length: 16384
- `nseq`: 3
- `noise_pad`: 200
- permutation count per group: min 6, max 6
- manifest/source/label reconstruction errors: none
- max reconstructed label delta: `4.99e-7`
- segment interior mismatches outside padded edges: 0

Conclusion: the long-sequence generator preserves source segment interiors and
label offsets correctly. The observed visual issues are not caused by wrong
label coordinate math or accidental source-body corruption.

### Long-Sequence Modulation And Join Metrics

| Dataset | Split | n | labels | std median | maxabs median | rmscv median | ptr median |
|---|---|---:|---:|---:|---:|---:|---:|
| `yolo_dataset_long` | train | 2400 | 9792 | 0.670 | 2.34 | 3.10 | 3.48 |
| `yolo_dataset_long` | val | 720 | 3288 | 0.517 | 1.90 | 2.98 | 3.64 |
| `yolo_dataset_long` | test | 720 | 2976 | 0.613 | 2.40 | 3.26 | 3.82 |
| `yolo_dataset_long_smoke` | train | 12 | 36 | 0.172 | 0.843 | 0.748 | 5.04 |
| `yolo_dataset_long_smoke` | val | 6 | 18 | 0.276 | 0.941 | 1.16 | 3.17 |
| `yolo_dataset_long_smoke` | test | 6 | 24 | 0.784 | 2.41 | 4.46 | 3.07 |

Join metrics:

| Dataset | Boundary count | jump / median abs diff p50 | p95 | p99 | max | edge/body RMS p50 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo_dataset_long` | 11520 | 10.49 | 27.66 | 33.93 | 45.03 | 0.688 | 3.120 | 7.728 |
| `yolo_dataset_long_smoke` | 48 | 13.49 | 31.87 | 33.53 | 33.53 | 0.934 | 3.851 | 4.447 |

Interpretation:

- Large normalized join jumps are real and expected from the current generator:
  independent noise chunks are spliced at every segment edge.
- Some joins have edge RMS more than 3x the surrounding body RMS at p95.
- The high `rmscv` in `yolo_dataset_long` confirms the “big modulation” seen in
  visualization. This is induced by concatenating heterogeneous source classes
  and noise-padded edges, not by a file write error.
- Because the same group is expanded into all permutations, a source segment can
  appear many times. Top reuse in `yolo_dataset_long` is 72 appearances for a
  source within a split. This is expected from 24 permutations per group, but it
  amplifies any problematic source segment or padding pattern.

## Decimation Risk

The decimation sweep uses long sequences of 65536 samples and evaluates shorter
input lengths such as 4096 via `AdaptiveBandpassDecimate`.

Risk path:

1. `yolo_dataset_long` creates discontinuities at joins.
2. Historical decimation filtered the whole 65536-sample signal with one FFT.
3. FFT filtering assumes periodic/global structure and can leak join artifacts
   across the entire signal.
4. After striding to 4096, these artifacts can appear as large modulation or
   ringing that was not present in the original source segments.

Mitigation already implemented in code:

- `AdaptiveBandpassDecimate` now supports `chunk_length`.
- `train_detection` infers `signal_lengths.source_segment` from
  `dataset.yaml`.
- New long-sequence decimation runs should use `chunk_length=16384` and record
  `decim_segment_length=16384` in run JSON.

Important limitation:

- Existing D>1 checkpoints/runs produced before this change remain trained with
  the old global FFT behavior unless they are rerun.

## Risk Register

| Risk | Affected datasets | Severity | Evidence | Recommendation |
|---|---|---|---|---|
| Missing reproducibility metadata | `yolo_dataset` | High | `generation_params` and `audit_results` absent | Treat as legacy; prefer `yolo_dataset_v3` for new work |
| YAML count mismatch | `yolo_dataset` | Medium | YAML train says 429/class, files are 451/444/444 | Regenerate or repair YAML before using counts in reports |
| Very wide labels | `yolo_dataset` | Medium | 14 labels >= 0.5 across splits | Prefer v3 labels or rerun strict audit |
| Class-scale amplitude mixture | all single-segment datasets | Medium | `10um` std median around 0.8-0.95 vs `2um` around 0.10 | Keep per-signal normalization; do not compare raw amplitude across classes naively |
| Train-only augmentation shift | `yolo_dataset`, `yolo_dataset_v3` | Medium | balancing adds train samples only | Report train/val/test stats separately |
| Join discontinuities | long datasets | High | join jump p50 10.49, p95 27.66 in `yolo_dataset_long` | Replace hard edge padding with crossfade/taper or generate smoother joins |
| Long-sequence block modulation | long datasets | High | `rmscv` median around 3.0 in `yolo_dataset_long` | Add modulation audit before training; consider amplitude matching per segment |
| Historical global FFT decimation leakage | old decim sweep runs | High | old transform filtered 65k sequence globally | Rerun D>1 runs with chunked decimation |
| Source reuse amplification | long datasets | Medium | top source reuse 72 appearances | Track source reuse in leaderboard/report; avoid treating permutations as independent raw evidence |

## Recommendations

1. Use `yolo_dataset_v3` as the default single-segment source dataset.
   It has generation metadata, tracking audit results, matching YAML counts,
   and no labels wider than half the signal.

2. Treat `yolo_dataset` as legacy.
   It is still structurally readable, but it lacks provenance and has YAML/file
   count mismatches plus wide labels.

3. Regenerate long-sequence datasets if waveform realism matters.
   The current long-sequence labels are correct, but joins are not physically
   smooth. The generator should add a taper/crossfade or amplitude-matched
   transition policy instead of hard replacement and direct concatenation.

4. Rerun decimation sweep D>1 after the chunked decimation fix.
   Existing old decimation results should be marked as contaminated by possible
   global FFT leakage across joins.

5. Add a pre-training integrity gate for future datasets.
   Minimum metrics: file/label pairing, label bounds, NaN/Inf, per-split counts,
   robust amplitude outliers, label width distribution, block-RMS CV, and
   long-sequence join jump/RMS ratios.

6. Keep visualization faithful to run preprocessing.
   For decimated runs, visualization must apply the same decimation and the same
   `decim_segment_length` recorded in the run JSON. Legacy JSONs without that
   field should be interpreted as global FFT decimation.

## Commands Run

- `find . -maxdepth 2 -name dataset.yaml -print`
- Python audit over all dataset YAMLs, signals, labels, manifests, and rejection
  logs using `../P0/venv/bin/python`
- `sed -n '1,140p' docs/archive/experiments/compare_v2_v3_report.md`

No training, regeneration, or dataset mutation was performed.
