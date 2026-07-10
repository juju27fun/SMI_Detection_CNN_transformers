# Dataset Status Registry

Date: 2026-05-07

Source: `docs/archive/datasets/DATASET_PIPELINE_AUDIT.md` dated 2026-05-06.

This registry is the current trust-status reference for P1 dataset artefacts and
decimation outputs. It does not mutate any dataset; it records how each artefact
should be treated in training, reports, leaderboards, and follow-up audits.

## Status Labels

| Label | Meaning |
|---|---|
| `trusted_single_segment` | Preferred 16,384-sample dataset for new single-segment detection and segmentation work. |
| `structurally_valid_waveform_risk` | File/label reconstruction is valid, but waveform integrity risks must be fixed or disclosed. |
| `wave4_smoke_validated` | Local long-sequence smoke artefact generated with Wave 4 smoothing and validated by strict long audit. |
| `wave4_long_validated` | Full long-sequence artefact generated with Wave 4 smoothing and validated by strict long audit plus smoke training. |
| `wave5_chunked_decimation_validated` | D>1 long-sequence training result using Wave 4 data and recorded source-segment chunked decimation metadata. |
| `wave6_pretraining_gate_enabled` | Training entry point has a non-destructive data gate with warn default and strict fail-fast mode. |
| `legacy_global_fft_decimation` | D>1 long-sequence result created without recorded `decim_segment_length`; treat as global FFT decimation unless proven otherwise. |

## Dataset Artefacts

| Artefact | Status | Evidence | Policy |
|---|---|---|---|
| `yolo_dataset_v3` | `trusted_single_segment` | Has `generation_params`, has `audit_results`, YAML counts match files, no labels wider than half the signal, strong tracking audit. | Use as the default single-segment source for new training and evaluation. |
| `yolo_dataset_long` | `structurally_valid_waveform_risk` | Manifest/source/label reconstruction passes, but join jump p50 is 10.49 and p95 is 27.66; block-RMS CV median is around 3.0. | Do not treat as waveform-realistic without disclosure. Regenerate with smoother joins before using for primary long-sequence claims. |
| `yolo_dataset_long_smoke` | `structurally_valid_waveform_risk` | Smoke manifest/source/label reconstruction passes, but join jumps and edge/body RMS ratios remain high. | Use for narrow smoke checks only, not as evidence of final long-sequence data quality. |
| `yolo_dataset_long_wave4_smoke` | `wave4_smoke_validated` | Generated from `yolo_dataset_v3` with join smoothing. Strict long audit passes: 0 label reconstruction errors, 0 source-interior mismatches, join jump p95 0.201, edge/body RMS p95 1.192. | Use as the current local smoke artefact for Wave 4 validation before regenerating a full long dataset. |
| `yolo_dataset_long_wave4` | `wave4_long_validated` | Generated from `yolo_dataset_v3` with join smoothing. Strict long audit passes: 0 label reconstruction errors, 0 source-interior mismatches, join jump p95 0.164, edge/body RMS p95 1.341. One-epoch detection smoke passes. | Current validated full long-sequence artefact for new long-sequence work. Keep legacy `yolo_dataset_long` only for historical comparison. |
| `yolo_dataset_long_wave4_audited` | `wave4_long_validated` + `wave6_pretraining_gate_enabled` | Metadata-only derivative: YAML/manifest copied, splits symlinked to `yolo_dataset_long_wave4`, measured long audit embedded. Strict preflight D=4 passes without metadata warnings. | Preferred root for new strict-gated long-sequence reruns when zero-warning metadata is needed. |

## Decimation Results

| Artefact Class | Status | Evidence | Policy |
|---|---|---|---|
| Long-sequence D=1 runs | Dataset-status dependent | No decimation leakage path from global FFT, but still inherits long-sequence waveform risks. | Usable only with the relevant dataset status disclosed. |
| Long-sequence D>1 runs on `yolo_dataset_long_wave4` with `decim_segment_length=16384` | `wave5_chunked_decimation_validated` | Smoke training on `fcn1d-yolo-D4` records `dataset=yolo_dataset_long_wave4`, `native_length=65536`, `input_length=16384`, and `decim_segment_length=16384`. | Preferred format for new long-sequence decimation results and reruns. |
| Long-sequence D>1 runs without `decim_segment_length` | `legacy_global_fft_decimation` | Historical decimation filtered the full 65,536-sample sequence with one FFT. | Exclude from primary leaderboard or mark as legacy/global FFT. Rerun with chunked decimation before making final claims. |

## Reporting Rules

- Any result using `yolo_dataset_long` or `yolo_dataset_long_smoke` must disclose
  the join-discontinuity and block-RMS modulation risks unless generated after a
  documented long-sequence fix.
- Any long-sequence D>1 result without `decim_segment_length` must be labeled as
  legacy/global FFT decimation.
- New benchmark runs should record the dataset root, dataset status, native
  length, decimation factor, and `decim_segment_length` when decimation is used.

## Metadata Provenance Policy

- `generation_params=generated` means the parameters are present in
  `dataset.yaml` as generation-time metadata.
- `audit_results=measured` means post-generation audit metrics are present in
  `dataset.yaml`.
- Missing generation or audit metadata must remain `missing` unless a separate
  repair artefact labels it as inferred. Do not retrofit legacy YAML in place as
  if it were generated metadata.
- Split counts used in reports should be treated as
  `declared_yaml_compared_to_measured_files`: YAML is a declaration, file counts
  are the measured reference.

## Wave 1 Default Status

Wave 1 was applied on 2026-05-07 for the active single-segment runtime entry
points:

- `detseg/train_detection.py`, `detseg/train_segmentation.py`,
  `detseg/run_all_detection.py`, `detseg/run_all_segmentation.py`,
  `detseg/run_all_ood.py`, `detseg/run_ood.py`, `detseg/postprocess.py`, and
  `visualize_predictions.py` now default to `yolo_dataset_v3`.
- `generate_long_sequence_dataset.py` now defaults its source dataset to
  `./yolo_dataset_v3` while keeping `./yolo_dataset_long` as the output path.
- `YoloSignalDataset` emits a non-fatal warning when a dataset YAML lacks
  `generation_params`, lacks `audit_results`, or has split counts that diverge
  from files on disk.

## Wave 2 Metadata Audit Status

Wave 2 was applied on 2026-05-07 with `python -m detseg.audit_dataset`, a
non-destructive metadata/count audit.

- `yolo_dataset_v3`: strict status `pass`. Has generated provenance, measured
  audit results, matching split counts, zero invalid label rows, and zero labels
  with width >= 0.5.

## Wave 3 Label Quality Gate Status

Wave 3 was applied on 2026-05-07 by extending `python -m detseg.audit_dataset`
with configurable label-quality and tracking-audit gates.

- Label gates now report invalid rows, labels above `--wide-label-threshold`,
  labels near `--near-edge-threshold`, and per-class counts by split.
- Tracking gates validate class-level `audit_results`: event count,
  `tracking_ratio.p50`, `tracking_ratio.fraction_pass_1.5`,
  `duration_samples` quantiles, and rejection-log visibility.
- `yolo_dataset_v3`: strict status `pass`; zero wide labels, zero near-edge
  labels at the default 1% edge threshold, and tracking pass fractions are
  >= 0.998 for all particle classes.

## Wave 4 Long-Sequence Waveform Status

Wave 4 baseline audit and generator smoke fix were applied on 2026-05-07.

- Added `python -m detseg.audit_long_sequence` for non-destructive manifest,
  label-reconstruction, source-interior, join-jump, edge/body RMS, block-RMS CV,
  and source-reuse checks.
- Existing `yolo_dataset_long`: strict status `fail`; labels and source
  interiors reconstruct cleanly, but aggregate join jump p95 is 27.665 and
  edge/body RMS p95 is 4.506.
- Existing `yolo_dataset_long_smoke`: strict status `fail`; labels and source
  interiors reconstruct cleanly, but aggregate join jump p95 is 31.872 and
  edge/body RMS p95 is 4.535.
- `generate_long_sequence_dataset.py` now smooths joins inside the already
  label-unsafe padded edge regions by default. Use `--no-join-smooth` to
  reproduce legacy hard joins.
- A generated `/tmp/p1_yolo_dataset_long_wave4_smoke` smoke dataset passed
  strict long-sequence audit: 0 label reconstruction errors, 0 source-interior
  mismatches, join jump p95 0.144, edge/body RMS p95 1.217.
- Local `yolo_dataset_long_wave4_smoke` also passed strict audit and a
  one-epoch detection smoke: join jump p95 0.201, edge/body RMS p95 1.192,
  0 label reconstruction errors, 0 source-interior mismatches.
- Full `yolo_dataset_long_wave4` passed strict audit and one-epoch detection
  smoke: join jump p95 0.164, edge/body RMS p95 1.341, 0 label reconstruction
  errors, 0 source-interior mismatches.

## Wave 5 Decimation Fidelity Status

Wave 5 was applied on 2026-05-07 for long-sequence D>1 preprocessing.

- `detseg/train_detection.py` now emits a strong non-fatal warning when D>1
  decimation cannot infer or receive `decim_segment_length`, because that path
  uses global FFT filtering.
- `detseg/run_decim_sweep.py` now defaults to `yolo_dataset_long_wave4`, prints
  the intended D>1 chunking mode, and includes `dataset` plus
  `decim_segment_length` in aggregation summaries.
- Detection run JSONs now record `dataset` in addition to `native_length`,
  `decim_factor`, `input_length`, and `decim_segment_length`.
- Smoke validation on `yolo_dataset_long_wave4` with `D=4` and
  `decim_segment_length=16384` passed. The run JSON reports
  `dataset=yolo_dataset_long_wave4`, `native_length=65536`,
  `input_length=16384`, `decim_factor=4`, and
  `decim_segment_length=16384`; one-epoch `fcn1d+yolo` smoke reached
  `test_mAP@0.5=0.175`.

## Wave 6 Pre-Training Gate Status

Wave 6 was applied on 2026-05-07.

- Added `python -m detseg.preflight_data_gate` as the shared non-destructive
  pre-training gate.
- `detseg/train_detection.py` and `detseg/train_segmentation.py` run the gate
  in `--data-audit warn` mode by default; `--data-audit strict` fails before
  training when the applicable audit fails.
- `detseg/run_all_detection.py`, `detseg/run_all_segmentation.py`, and
  `detseg/run_decim_sweep.py` expose and forward `--data-audit` and
  `--data-audit-max-long-samples`.
- Validation:
  - `yolo_dataset_v3 --mode strict`: passes.
  - `yolo_dataset_long --mode strict`: fails on high join jump and edge/body
    RMS.
  - `yolo_dataset_long_wave4 --mode strict --decim-factor 4`: no fatal failure;
    it infers `decim_segment_length=16384` and reports only non-fatal metadata
    warnings for missing embedded `audit_results`/split counts.

## Known Pending Defaults

These references still default to legacy or waveform-risk artefacts after Wave
1 and should be handled in later waves:

- `generate_yolo_dataset.py` still defaults its output path to
  `./yolo_dataset`; this is a generation naming default, not a trust-status
  declaration.

## Next Required Fix

Next useful work is to execute the primary D>1 decimation rerun matrix on
`yolo_dataset_long_wave4_audited` with `--data-audit strict`.

## Wave 7 Rerun Boundary Status

Wave 7 preparation was started on 2026-05-07.

- Durable audit outputs were written under `audit_reports/` for
  `yolo_dataset_long_wave4` full long audit, D=4 preflight, and the D=4 strict
  smoke rerun summary.
- `DECIMATION_RERUN_POLICY.md` defines which historical D>1 runs are excluded
  or labeled legacy and which corrected reruns are comparable.
- A minimal `run_decim_sweep` rerun with `D=4`, `fcn1d+yolo`,
  `--data-audit strict`, and `yolo_dataset_long_wave4` completed successfully.
- A bounded `fcn1d+yolo` curve over `D=1,2,4,8,16` also completed with
  `--data-audit strict`; every D>1 JSON records `decim_segment_length=16384`,
  and D=1 remains explicitly non-decimated.
- Created `yolo_dataset_long_wave4_audited`, a metadata-only symlinked view of
  `yolo_dataset_long_wave4`. Full strict long audit passes with the same
  aggregate metrics, and strict D=4 preflight status is `pass` with no metadata
  warnings.
- A D=4 `fcn1d+yolo` training smoke on `yolo_dataset_long_wave4_audited`
  completed with `--data-audit strict`. Compared with the previous
  `yolo_dataset_long_wave4` D=4 smoke, all checked preprocessing and metric
  fields match except the expected `dataset` value.
- A controlled probe with `fcn1d,resnet1d` over `D=1,2,4,8,16` completed 10/10
  runs under `--data-audit strict`; every D>1 JSON records
  `decim_segment_length=16384`.
- The full-axis one-epoch compatibility probe on
  `yolo_dataset_long_wave4_audited` completed 35/35 runs across
  `fcn1d,resnet1d,inception1d,tcn1d,conv1d_gap,swin1d,convnext1d` and
  `D=1,2,4,8,16`. JSON validation found no missing runs and no dataset,
  `native_length`, or `decim_segment_length` metadata violations.
- The primary 50-epoch rerun remains pending and should be launched as a
  long, resumable job on `yolo_dataset_long_wave4_audited` with
  `--data-audit strict`, `--skip-existing`, and a dedicated non-legacy output
  root.
