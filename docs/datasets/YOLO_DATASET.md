# 1D YOLO Dataset for Particle Event Detection

> Dataset status note: after the 2026-05-06 integrity audit, `yolo_dataset_v3`
> is the trusted single-segment dataset for new benchmark work. The historical
> `yolo_dataset` remains structurally readable but is legacy: its YAML counts
> are stale relative to files on disk and it lacks full provenance metadata.
> See `DATASET_STATUS.md` before using generated counts in reports.

## Overview

`generate_yolo_dataset.py` builds a YOLO-style dataset from raw OFI (Optical Feedback Interferometry) signals. Each 1D signal is annotated with **event boundaries** (where particle bursts occur) and **class labels** (particle size). This enables training a 1D detection model that both localizes and classifies particle events.

**Task scope: detection only, 3 particle classes (`2um`, `4um`, `10um`).** Noise signals are embedded as **background** (empty labels) to reduce false positives; they are NOT a predicted class. See `DETECTION_DESIGN.md` for the full rationale behind this decision and the class-balancing strategy.

---

## Source Data

| Folder | Class ID | Class Name | Raw Files | Signal Length | Role |
|--------|----------|------------|-----------|---------------|------|
| `P1/C1_HF_5_10_2um_doublet2/` | 0 | 2um | 1202 | 16384 samples | particle |
| `P1/C1_HF_5_10_4um_doublet/` | 1 | 4um | 743 | 16384 samples | particle |
| `P1/C1_HF_5_10_10um_doublet/` | 2 | 10um | 943 | 16384 samples | particle |
| `P0/data/Noise/` | — (background) | noise | 305 | 16384 samples | background |

All signals are sampled at **2 MHz** (2,000,000 Hz), giving ~8.19 ms per recording.

Noise signals keep an internal tag `cid=3` only for file naming (`noise_{split}_{seq}.npy`) — their `.txt` label files are empty and they are never predicted as a class.

---

## Event Detection Protocol

For each particle signal (classes 0-2), the following pipeline extracts event boundaries automatically:

### Step 1 — DC Removal + Broadband Bandpass

```
signal -= mean(signal)
filtered = butter_bandpass_filter(signal, 7 kHz, 80 kHz, order=4, fs=2 MHz)
```

Removes the DC offset and isolates the frequency band where particle events occur.

### Step 2 — FFT and Doppler Peak Identification

```
amplitude, frequencies = FFT(filtered)
doppler_freq = freq_at_max_amplitude
```

The dominant frequency peak in the FFT corresponds to the Doppler shift caused by the particle crossing the laser beam. Signals with Doppler peaks outside the 7-80 kHz band are rejected.

### Step 3 — Narrow Bandpass Around Doppler Peak

```
narrow_filtered = butter_bandpass_filter(filtered, doppler - 7 kHz, doppler + 7 kHz)
```

A second, narrow bandpass (±7 kHz around the Doppler peak) suppresses out-of-band noise and isolates the particle event more cleanly. This is especially important for weak signals (e.g., 2 um particles).

### Step 4 — Hilbert Envelope

```
envelope = |hilbert(narrow_filtered)|
```

The analytic signal's magnitude gives a smooth envelope that traces the event amplitude over time, converting the oscillating burst into a single-peaked shape suitable for Gaussian fitting.

### Step 5 — Gaussian Fit

```
curve_fit(gaussian, x, envelope) -> amplitude, mean, stddev
```

A Gaussian model `A * exp(-(x - mu)^2 / (2 * sigma^2))` is fitted to the envelope. The fitted curve defines the event shape.

### Step 6 — Boundary Extraction at 30% Amplitude

```
threshold = 0.30 * amplitude
walk left/right from peak until gaussian(x) < threshold
```

Starting from the Gaussian peak, the algorithm walks outward in both directions until the fitted curve drops below 30% of its peak amplitude. These crossing points define `left_idx` and `right_idx`.

### Step 7 — Doublet Detection

After extracting the primary event, the residual (envelope minus primary Gaussian) is checked for a second peak. A second event is accepted only if the residual peak satisfies **both** (a) it exceeds 30 % of the primary amplitude **and** (b) it exceeds 3× the median envelope value outside the primary event region (noise-floor gate). The dual criterion suppresses spurious doublets in low-SNR signals (e.g., 2 um) where the envelope noise floor alone can cross the 30 % relative threshold.

---

## Quality Filters

A signal is **rejected** (excluded from the dataset) if any of these conditions are met:

| Filter | Condition | Reason |
|--------|-----------|--------|
| Broadband filter failure | `butter_bandpass_filter` raises an exception | `broadband_filter_failed` |
| Doppler outside band | Peak frequency < 7 kHz or > 80 kHz | `doppler_outside_band` |
| Narrow band invalid | Computed narrow band limits are invalid | `narrow_band_invalid` |
| Narrow bandpass failure | Second filter raises an exception | `narrow_bandpass_failed` |
| Gaussian fit failure | `curve_fit` does not converge | `gaussian_fit_failed` |
| Invalid parameters | Fitted amplitude <= 0 or stddev = 0 | `invalid_gaussian_params` |
| Peak not localized | Gaussian peak / edge value < 1.5 | `peak_not_localized` |
| Gaussian too broad | stddev > 25% of signal length | `gaussian_too_broad` |
| Width too small | Event width < 1% of signal | `width_too_small` |
| Width too large | Event width > 50% of signal | `width_too_large` |
| Spans full signal | Event touches both edges (< 2% margin) | `event_spans_full_signal` |

---

## Noise Handling (Background)

Noise signals have **no particle events**. They are included as-is from `P0/data/Noise/` with empty label files, so any YOLO-style loader treats them as background (useful hard negatives — they penalize spurious detections during training without being predicted as a class). Two optional modes are available:

- **Segment slicing**: `--noise_segment_len 2500` slices each 16384-sample noise file into non-overlapping segments of the specified length, creating more samples.
- **Target count**: `--noise_target 800` randomly subsamples noise to a fixed count after slicing.

By default, all 305 full-length noise files are used without slicing. Noise is **never augmented** (the background class does not need balancing).

---

## Class Balancing (train split only)

To compensate for the very different acceptance rates (2 um ≈ 34 %, 4 um ≈ 83 %, 10 um ≈ 59 %), the generator now applies two levels of mitigation **by default**:

### Level 1 — Signal-level recovery
`--relaxed_peak_ratio 1.2` and `--retry_gaussian` are enabled by default, which retries rejected signals with looser thresholds. Signals accepted this way are tagged `accepted_relaxed` in `rejection_log.csv`.

### Level 2 — Augmentation-based oversampling
After the stratified split, the **train split only** is balanced via mild augmentations until every particle class reaches the majority count (or `--balance_target N` if specified). Augmented copies are written with a distinct `_aug_` prefix (e.g., `2um_train_aug_0042.npy`) for auditability and counted separately under `balancing.added_train` in `dataset.yaml`.

| Aug type | Range | Label change |
|---|---|---|
| `amplitude` | factor ∈ [0.85, 1.15] | none |
| `noise` | additive Gaussian, σ = (3–8 %)·std(signal) | none |
| `combined` | amplitude ∈ [0.9, 1.1] + noise σ = (3–6 %)·std(signal) | none |

Event positions are **not** shifted, so labels remain valid without re-running the detection pipeline. Val and test splits are never touched, preventing any data leakage.

**Disable** with `--no-balance`, `--no-retry_gaussian`, `--relaxed_peak_ratio 0`.

See `DETECTION_DESIGN.md` for the full justification.

---

## Output Format

```
yolo_dataset/
├── train/
│   ├── signals/        # .npy files (float64, shape (16384,))
│   └── labels/         # .txt files (one per signal)
├── val/
│   ├── signals/
│   └── labels/
├── test/
│   ├── signals/
│   └── labels/
└── dataset.yaml
```

### Label Format

Each `.txt` file has one line per detected event (empty for noise):

```
class_id center_normalized width_normalized
```

- `class_id`: integer (0=2um, 1=4um, 2=10um). Noise signals have empty label files — they are background, not a class.
- `center_normalized`: event center position, normalized to [0, 1] relative to signal length
- `width_normalized`: event width, normalized to [0, 1] relative to signal length

Example — singlet:
```
0 0.763000 0.158000
```

Example — doublet (two lines):
```
1 0.857025 0.103577
1 0.203491 0.053589
```

Example — noise (empty file):
```
```

### File Naming

```
{classname}_{split}_{index:04d}.npy
{classname}_{split}_{index:04d}.txt
```

Examples: `2um_train_0042.npy`, `noise_val_0003.txt`

### dataset.yaml

```yaml
path: /absolute/path/to/yolo_dataset
train: train/signals
val: val/signals
test: test/signals
nc: 3
names: ['2um', '4um', '10um']
sampling_frequency_hz: 2000000
signal_lengths: {particles: 16384, noise: 16384}
splits:
  train: {2um: 650, 4um: 650, 10um: 650, background: 213}
  val:   {2um: 85,  4um: 95,  10um: 90,  background: 46}
  test:  {2um: 85,  4um: 96,  10um: 90,  background: 46}
balancing:
  enabled: true
  target_per_class: 650
  added_train: {2um: 180, 4um: 0, 10um: 60}
```

(Values above are illustrative — the real counts depend on the raw signal recovery yield.)

---

## Commands

### Generate the dataset (default settings)

```bash
cd P1/
python3 generate_yolo_dataset.py --output ./yolo_dataset
```

### Full command with all options

```bash
python3 generate_yolo_dataset.py \
    --output ./yolo_dataset \
    --data_root . \
    --noise_dir ../P0/data/Noise \
    --fs 2000000 \
    --seed 42 \
    --train_ratio 0.70 \
    --val_ratio 0.15 \
    --test_ratio 0.15 \
    --threshold 0.30 \
    --peak_ratio 1.5
```

### With noise slicing (to boost noise class count)

```bash
python3 generate_yolo_dataset.py \
    --output ./yolo_dataset \
    --noise_segment_len 2500 \
    --noise_target 800
```

### CLI Arguments Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--output` | `./yolo_dataset` | Output directory path |
| `--data_root` | `.` | Root directory containing particle folders |
| `--noise_dir` | `../P0/data/Noise` | Noise directory (relative to `data_root`) |
| `--fs` | `2000000` | Sampling frequency in Hz |
| `--seed` | `42` | Random seed for reproducibility |
| `--train_ratio` | `0.70` | Fraction of data for training |
| `--val_ratio` | `0.15` | Fraction of data for validation |
| `--test_ratio` | `0.15` | Fraction of data for testing |
| `--threshold` | `0.30` | Gaussian amplitude fraction for boundary detection |
| `--peak_ratio` | `1.5` | Minimum ratio of Gaussian peak to edge values |
| `--noise_target` | `0` | Target noise count after slicing (0 = use all) |
| `--noise_segment_len` | `0` | Slice noise into segments of this length (0 = full files) |
| `--relaxed_peak_ratio` | `1.2` | Relaxed `peak_ratio` for retry on `peak_not_localized` (0 = disabled). Aggressively recovers weak 2 um signals. |
| `--retry_gaussian` / `--no-retry_gaussian` | `True` | Retry `gaussian_fit_failed` with broader initial guess (`stddev=N/5`, `maxfev=20000`). |
| `--balance` / `--no-balance` | `True` | Oversample minority particle classes in the train split via augmentation. |
| `--balance_target` | `0` | Target sample count per particle class after balancing (0 = use max accepted count). |

---

## Current Dataset Statistics

Generated with default settings (`--seed 42`):

| | 2um | 4um | 10um | noise | Total |
|---|---|---|---|---|---|
| **Raw files** | 1202 | 743 | 943 | 305 | 3193 |
| **Accepted** | 406 (34%) | 619 (83%) | 558 (59%) | 305 (100%) | 1888 |
| **Rejected** | 796 | 124 | 363 | 0 | 1283 |
| **Doublets** | - | - | - | - | 478 |

**Split breakdown:**

| Split | 2um | 4um | 10um | noise | Total |
|-------|-----|-----|------|-------|-------|
| train | 284 | 433 | 391 | 213 | 1321 |
| val | 61 | 93 | 83 | 46 | 283 |
| test | 61 | 93 | 84 | 46 | 284 |

**Top rejection reasons:**

| Reason | 2um | 4um | 10um |
|--------|-----|-----|------|
| `peak_not_localized` | 449 | 90 | 244 |
| `gaussian_fit_failed` | 211 | 30 | 107 |
| `width_too_large` | 115 | 4 | 18 |

The 2 um class has the lowest acceptance rate because smaller particles produce weaker OFI signals with lower SNR, making it harder to isolate a localized Gaussian envelope.

---

## Dependencies

```
numpy
scipy
scikit-learn
pyyaml
```

Install with:
```bash
pip install numpy scipy scikit-learn pyyaml
```

---

## Reused Functions

The event detection pipeline reuses logic from the existing codebase:

| Function | Original Source | Usage |
|----------|----------------|-------|
| `FFT_calc()` | `Support_Functions.py:10` | FFT to find Doppler peak |
| `butter_bandpass_filter()` | `Support_Functions.py:40` | Broadband + narrow bandpass |
| `gaussian()` | `Support_Functions.py:76` | Gaussian model for curve fitting |
| Event detection logic | `TAB_1_Signal_Analysis.py:398-458` | Hilbert + Gaussian fit + boundary walk |

---

## Additional Outputs

### `rejection_log.csv`

Written to the output directory after processing. Contains per-sample rejection data with columns:

| Column | Description |
|--------|-------------|
| `file` | Source `.npy` filename |
| `class` | Particle class name |
| `reason` | Rejection reason (e.g., `peak_not_localized`) or `accepted_relaxed` / `doublet_fit_failed` |
| `note` | `accepted_relaxed` for signals accepted via `--relaxed_peak_ratio`, `warning_only` for doublet fit failures, empty otherwise |

### Post-generation validation

After writing all files, the script validates the dataset:
- Checks 1:1 correspondence between `.npy` signals and `.txt` labels in each split
- Verifies label format (3 space-separated values per line)
- Validates `class_id` is in `[0, nc)`, `center` and `width` are in `[0, 1]`, and event bounds don't exceed `[0, 1]`

### Noise length mismatch warning

When `--noise_segment_len` produces segments of a different length than particle signals (16384), a warning is printed and the `dataset.yaml` includes a `signal_lengths` key documenting both lengths.

### Relaxed filtering for weak-SNR classes

The `--relaxed_peak_ratio` flag enables a two-pass approach for signals rejected with `peak_not_localized`:
1. First pass: standard `--peak_ratio` threshold
2. If rejected, retry with the relaxed threshold
3. Signals accepted via the relaxed path are tagged `accepted_relaxed` in `rejection_log.csv`

The `--retry_gaussian` flag retries `gaussian_fit_failed` signals with a broader initial stddev (`N/5` instead of `N/10`) and higher iteration limit (`maxfev=20000`).

Example usage to improve 2um acceptance rate:
```bash
python3 generate_yolo_dataset.py \
    --output ./yolo_dataset \
    --relaxed_peak_ratio 1.2 \
    --retry_gaussian
```
