# Dataset Pipeline Fix Plan

Date: 2026-05-07

Source audit: `docs/archive/datasets/DATASET_PIPELINE_AUDIT.md`, dated 2026-05-06.

Scope: fixes for dataset generation, provenance, label quality, long-sequence
waveform integrity, decimation fidelity, and future integrity gates. This plan
does not assume existing training results are valid if they depend on known
dataset or preprocessing risks.

## Goals

- Make `data/yolo/canonical/yolo_dataset_v3` the trusted single-segment baseline.
- Stop relying on legacy `removed legacy single-segment dataset` counts or undocumented provenance.
- Regenerate or replace long-sequence datasets when waveform realism matters.
- Invalidate or rerun old D>1 decimation results affected by global FFT leakage.
- Add repeatable pre-training data-integrity gates so future datasets cannot
silently drift.

## Non-Goals

- Do not manually edit generated labels as a primary fix.
- Do not mutate existing datasets in place unless the change is strictly
metadata repair and is backed by an audit note.
- Do not rerun all benchmark training before the data and preprocessing fixes
are locked.

## Wave 0 - Baseline Freeze And Triage

Purpose: create a clear decision boundary between trusted, legacy, and invalid
artefacts before changing generation behavior.

Implementation status: completed on 2026-05-07. Added `DATASET_STATUS.md`,
annotated the main dataset/implementation docs, and documented remaining legacy
defaults for Wave 1. No training defaults or datasets were changed in this wave.

### Problems Addressed

- Missing reproducibility metadata in `removed legacy single-segment dataset`.
- YAML count mismatch in `removed legacy single-segment dataset`.
- Historical D>1 decimation results may be contaminated.
- Ambiguity around which dataset is canonical.

### Steps

1. Create a dataset status registry.
   - Add a small tracked document or YAML registry such as
     `DATASET_STATUS.md`.
   - Mark `data/yolo/canonical/yolo_dataset_v3` as `trusted_single_segment`.
   - Mark `removed legacy single-segment dataset` as `removed_legacy_single_segment`.
   - Mark `data/yolo/legacy/yolo_dataset_long` and `data/yolo/legacy/yolo_dataset_long_smoke` as
     `structurally_valid_waveform_risk`.
   - Mark old D>1 runs without `decim_segment_length` as
     `legacy_global_fft_decimation`.

2. Add a note to benchmark/reporting docs.
   - Any table using `removed legacy single-segment dataset` counts must be labeled legacy.
   - Any result using old long-sequence D>1 decimation must disclose possible
     global FFT leakage.

3. Verify no active default still points to `removed legacy single-segment dataset` when the user expects
   the current canonical data.
   - Search CLI defaults, scripts, README snippets, run JSON templates, and
     orchestration configs.
   - Prefer changing examples/defaults to `data/yolo/canonical/yolo_dataset_v3` only after Wave 1
     confirms no training code assumes the old path.

### Acceptance Criteria

- There is one visible source of truth for dataset status.
- `removed legacy single-segment dataset` is no longer implicitly treated as canonical in docs or plans.
- Old D>1 decimation results are clearly marked as legacy unless rerun.

### Suggested Checks

```bash
rg -n "removed legacy single-segment dataset|data/yolo/canonical/yolo_dataset_v3|decim_segment_length|decimation" \
  --glob '!wandb/**' --glob '!outputs/detection/detseg_output*/**'
```

## Wave 1 - Single-Segment Dataset Canonicalization

Purpose: make `data/yolo/canonical/yolo_dataset_v3` the default safe source for normal 16,384-sample
training and evaluation.

Implementation status: completed on 2026-05-07. Runtime defaults and examples
now point at `data/yolo/canonical/yolo_dataset_v3`; `generate_long_sequence_dataset.py` uses
`./data/yolo/canonical/yolo_dataset_v3` as its default source; `YoloSignalDataset` warns
non-fatally for missing provenance/audit metadata or stale split counts.

### Problems Addressed

- `removed legacy single-segment dataset` lacks `generation_params` and `audit_results`.
- `removed legacy single-segment dataset` YAML counts do not match actual files.
- `removed legacy single-segment dataset` contains very wide labels.
- `data/yolo/canonical/yolo_dataset_v3` is stronger but must be consistently selected.

### Steps

1. Audit current code defaults.
   - Check `generate_yolo_dataset.py`, `detseg/train_detection.py`,
     `detseg/train_segmentation.py`, orchestrators, smoke tests, and docs.
   - Identify defaults or examples that point to `removed legacy single-segment dataset`.

2. Change default training and benchmark examples to `data/yolo/canonical/yolo_dataset_v3` where
   appropriate.
   - Keep backward compatibility: CLI users should still be able to pass
     `--data-dir removed legacy single-segment dataset`.
   - Do not silently rewrite old output JSONs.

3. Add a loader warning for legacy datasets.
   - If `dataset.yaml` lacks `generation_params`, emit a concise warning.
   - If YAML counts and actual file counts differ, warn once per dataset root.
   - Avoid making this fatal until Wave 5 introduces explicit gate modes.

4. Keep `removed legacy single-segment dataset` available for historical comparisons only.
   - Do not repair labels manually.
   - If YAML repair is needed for reports, generate a separate audit repair note
     and preserve the legacy status.

### Acceptance Criteria

- New single-segment training examples use `data/yolo/canonical/yolo_dataset_v3`.
- The loader or preflight path surfaces missing provenance and count mismatch.
- Existing commands with explicit `--data-dir removed legacy single-segment dataset` still run.

### Suggested Checks

```bash
python -m detseg.tests.smoke_train
python -m detseg.tests.smoke_seg
```

## Wave 2 - Provenance And Count Repair Policy

Purpose: make metadata reliable without pretending legacy artefacts are newly
generated.

Implementation status: completed on 2026-05-07. Added
`python -m detseg.audit_dataset` as a non-destructive metadata/count audit,
documented the `generated|measured|missing` provenance policy, and validated
legacy `removed legacy single-segment dataset` vs canonical `data/yolo/canonical/yolo_dataset_v3`.

### Problems Addressed

- Missing `generation_params` and `audit_results`.
- YAML/file count drift.
- Poor reproducibility for legacy datasets.

### Steps

1. Define metadata policy in code and docs.
   - `generation_params` means parameters are known from generation time.
   - `audit_results` means measured post-generation integrity results.
   - Retroactive inferred metadata must be labeled as inferred.

2. Add or update a metadata audit utility.
   - Reuse patterns from `enrich_dataset_v2_fixed2.py` where appropriate.
   - Output should distinguish `generated`, `inferred`, and `measured`.
   - It should never overwrite `generation_params` without a backup or explicit
     flag.

3. Add a count reconciliation command.
   - Compare YAML split counts to actual `signals/*.npy` and labels.
   - For legacy datasets, output a proposed corrected count block rather than
     mutating by default.
   - For new generated datasets, fail strict mode on mismatch.

4. Decide whether to repair `removed legacy single-segment dataset` YAML.
   - Recommended default: do not repair in place; document as legacy.
   - If a report needs actual counts, generate a separate corrected metadata
     artefact or note.

### Acceptance Criteria

- New datasets cannot pass strict audit with stale YAML counts.
- Legacy inferred metadata is visibly distinguishable from original generation
  metadata.
- Reports can cite actual counts without trusting stale YAML fields.

Validation result: `removed legacy single-segment dataset --strict` exits non-zero due missing
generation/audit metadata, stale counts, and wide labels; `data/yolo/canonical/yolo_dataset_v3
--strict` passes.

### Suggested Checks

```bash
../P0/venv/bin/python -m detseg.audit_dataset --data-dir removed legacy single-segment dataset
../P0/venv/bin/python -m detseg.audit_dataset --data-dir removed legacy single-segment dataset --strict
../P0/venv/bin/python -m detseg.audit_dataset --data-dir data/yolo/canonical/yolo_dataset_v3 --strict
```

## Wave 3 - Label Quality And Detector Gate Follow-Up

Purpose: preserve the strong v3 label quality and make detector acceptance
behavior auditable.

Implementation status: completed on 2026-05-07. Extended
`python -m detseg.audit_dataset` with configurable label-quality gates,
per-class split summaries, and `audit_results` tracking/duration/rejection-log
checks.

### Problems Addressed

- Legacy wide labels in `removed legacy single-segment dataset`.
- v3 labels are cleaner but acceptance/rejection is strongly shaped by gates.
- Detector v2 and v3 are broadly consistent but not identical.

### Steps

1. Make v3 strict audit the default for new production generation.
   - Keep `--audit-strict` available and documented.
   - Ensure thresholds are stored under `generation_params.audit`.

2. Add a label-width gate to dataset audit.
   - Warning: any label width >= 0.5.
   - Severe/fatal in strict mode: fraction above configured threshold.
   - Report by split and class.

3. Add tracking-ratio regression checks.
   - Recompute or read `audit_results`.
   - Track event count, tracking ratio p50, pass fraction >= 1.5, and duration
     quantiles.
   - Compare new generation against `data/yolo/canonical/yolo_dataset_v3` baseline.

4. Add rejection-log summary to every generation report.
   - Count top rejection reasons by class.
   - Surface large shifts in rejection reason distribution.
   - Treat major shifts as investigate, not automatically bad.

### Acceptance Criteria

- New generated datasets have no silent very-wide-label regression.
- Tracking audit metrics are recorded and comparable.
- Rejection behavior is visible enough to explain label availability changes.

Validation result: `removed legacy single-segment dataset --strict` fails with wide-label, stale-count,
and missing-provenance warnings; `data/yolo/canonical/yolo_dataset_v3 --strict` passes with zero
wide/near-edge labels and valid tracking audit metrics.

### Suggested Checks

```bash
../P0/venv/bin/python -m detseg.audit_dataset --data-dir removed legacy single-segment dataset --strict
../P0/venv/bin/python -m detseg.audit_dataset --data-dir data/yolo/canonical/yolo_dataset_v3 --strict
../P0/venv/bin/python -m detseg.audit_dataset --data-dir data/yolo/canonical/yolo_dataset_v3 \
  --strict --json-out /tmp/p1_audit_v3.json
```

## Wave 4 - Long-Sequence Generator Fix

Purpose: fix waveform realism for long-sequence datasets while preserving
correct label reconstruction.

Implementation status: completed on 2026-05-07. Added
`python -m detseg.audit_long_sequence`, audited existing long datasets, and
added default join smoothing inside padded edge regions to
`generate_long_sequence_dataset.py`. Smoke and full Wave 4 long datasets passed
strict long-sequence audit; full smoke training also completed.

### Problems Addressed

- Hard join discontinuities in long datasets.
- High block-RMS modulation by construction.
- Edge/body RMS spikes.
- Source reuse amplification from all permutations.

### Steps

1. Add a baseline long-sequence audit command before editing behavior.
   - Measure manifest reconstruction.
   - Measure source interior preservation.
   - Measure join jump ratios.
   - Measure edge/body RMS ratios.
   - Measure block-RMS CV.
   - Measure source reuse per split.

2. Implement smoother join policy in `generate_long_sequence_dataset.py`.
   - Option A: taper/crossfade segment boundaries.
   - Option B: amplitude-match local edge regions before concatenation.
   - Option C: reduce or replace hard independent noise padding.
   - Keep labels unchanged unless events overlap modified edge regions.

3. Preserve label correctness constraints.
   - Continue dropping labels that overlap unsafe edge regions.
   - Reconstruct labels from manifest after generation.
   - Keep max reconstructed label delta near current tolerance, around
     `5e-7`.

4. Reduce source reuse amplification.
   - Add a configurable cap on permutations per group.
   - Record source reuse stats in `dataset.yaml` or `manifest` summary.
   - Avoid treating all permutations as independent evidence in reports.

5. Generate a smoke long dataset first.
   - Compare old vs new smoke metrics.
   - Only then regenerate full long datasets.

### Acceptance Criteria

- Structural reconstruction remains clean: no manifest/source/label errors.
- Join jump p50 and p95 are materially lower than the audited baseline.
- Edge/body RMS p95 is reduced from the current high-risk range.
- Block-RMS CV is reduced or explicitly justified by the new generation design.
- Source reuse stats are recorded.

Current validation:

- Existing `data/yolo/legacy/yolo_dataset_long --strict`: fails waveform gates; label
  reconstruction errors 0, interior mismatches 0, join jump p95 27.665,
  edge/body RMS p95 4.506.
- Existing `data/yolo/legacy/yolo_dataset_long_smoke --strict`: fails waveform gates; label
  reconstruction errors 0, interior mismatches 0, join jump p95 31.872,
  edge/body RMS p95 4.535.
- `/tmp/p1_yolo_dataset_long_wave4_smoke --strict`: passes; label
  reconstruction errors 0, interior mismatches 0, join jump p95 0.144,
  edge/body RMS p95 1.217.
- `data/yolo/long_sequence/yolo_dataset_long_wave4_smoke --strict`: passes; label reconstruction
  errors 0, interior mismatches 0, join jump p95 0.201, edge/body RMS p95
  1.192. A one-epoch detection smoke also completed successfully.
- `data/yolo/long_sequence/yolo_dataset_long_wave4 --strict`: passes; label reconstruction errors 0,
  interior mismatches 0, join jump p95 0.164, edge/body RMS p95 1.341. A
  one-epoch detection smoke completed successfully.

### Suggested Checks

```bash
../P0/venv/bin/python -m detseg.audit_long_sequence --data-dir data/yolo/legacy/yolo_dataset_long --strict
../P0/venv/bin/python -m detseg.audit_long_sequence --data-dir data/yolo/legacy/yolo_dataset_long_smoke --strict
../P0/venv/bin/python generate_long_sequence_dataset.py --output /tmp/p1_yolo_dataset_long_wave4_smoke \
  --nseq 3 --noise-pad 200 --n-groups-train 1 --n-groups-val 1 --n-groups-test 1 --max-perms 2
../P0/venv/bin/python -m detseg.audit_long_sequence --data-dir /tmp/p1_yolo_dataset_long_wave4_smoke --strict
../P0/venv/bin/python generate_long_sequence_dataset.py --output data/yolo/long_sequence/yolo_dataset_long_wave4_smoke \
  --nseq 3 --noise-pad 200 --n-groups-train 2 --n-groups-val 1 --n-groups-test 1
../P0/venv/bin/python -m detseg.audit_long_sequence --data-dir data/yolo/long_sequence/yolo_dataset_long_wave4_smoke --strict
../P0/venv/bin/python generate_long_sequence_dataset.py --output data/yolo/long_sequence/yolo_dataset_long_wave4 \
  --nseq 4 --noise-pad 300 --n-groups-train 100 --n-groups-val 30 --n-groups-test 30
../P0/venv/bin/python -m detseg.audit_long_sequence --data-dir data/yolo/long_sequence/yolo_dataset_long_wave4 --strict
../P0/venv/bin/python -m detseg.tests.smoke_train --data-dir data/yolo/long_sequence/yolo_dataset_long_wave4 \
  --epochs 1 --batch-size 4 --num-workers 0
```

## Wave 5 - Decimation Fidelity Fix And Rerun Policy

Purpose: ensure decimation does not spread long-sequence join artefacts across
the whole signal.

Implementation status: completed on 2026-05-07 for the training/sweep path.
New D>1 long-sequence runs default to `data/yolo/long_sequence/yolo_dataset_long_wave4`, warn when they
fall back to global FFT decimation, and persist the dataset root plus
`decim_segment_length` in JSON outputs.

### Problems Addressed

- Historical global FFT decimation leakage.
- Missing `decim_segment_length` in legacy run JSONs.
- Visualization may not match training preprocessing.

### Steps

1. Verify chunked decimation is active for new long-sequence runs.
   - Confirm `AdaptiveBandpassDecimate(chunk_length=16384)` is used when the
     source dataset records `signal_lengths.source_segment`.
   - Confirm run JSON stores `decim_segment_length=16384`.

2. Add a preflight assertion for long decimated runs.
   - If decimation factor D > 1 and dataset length is a concatenated long
     sequence, require chunked mode unless explicitly overridden.
   - Emit a strong warning for legacy JSONs without `decim_segment_length`.

3. Update plotting and visualization paths.
   - Visualization must read the run JSON preprocessing fields.
   - Legacy missing `decim_segment_length` means global FFT interpretation.

4. Rerun old D>1 decimation sweeps after Wave 4 if long datasets are
   regenerated.
   - Keep old results archived but excluded from primary leaderboard.
   - Compare new vs old performance and waveform visualizations.

### Acceptance Criteria

- New D>1 long-sequence run JSONs contain `decim_segment_length=16384`.
- Plotting uses the same decimation mode as training.
- Old D>1 global FFT results are excluded or clearly labeled legacy.

Validation result: a one-epoch `fcn1d+yolo` D=4 smoke run on
`data/yolo/long_sequence/yolo_dataset_long_wave4` completed successfully with
`AdaptiveBandpassDecimate(target_length=16384, native_length=65536,
chunk_length=16384, factor=4)`. The JSON at
`/tmp/p1_decim_smoke_wave5/runs/fcn1d-yolo-D4-seed42-wave5smoke.json` records
`dataset=data/yolo/long_sequence/yolo_dataset_long_wave4`, `decim_factor=4`,
`decim_segment_length=16384`, `native_length=65536`, `input_length=16384`, and
`test_mAP@0.5=0.175`. Aggregation also carries `dataset` and
`decim_segment_length` into `summary.csv` and `summary_by_backbone_decim.csv`.

### Suggested Checks

```bash
../P0/venv/bin/python - <<'PY'
from detseg.train_detection import _infer_decim_chunk_length
print(_infer_decim_chunk_length("data/yolo/long_sequence/yolo_dataset_long_wave4", 65536))
PY

../P0/venv/bin/python -m detseg.train_detection \
  --backbone fcn1d --head yolo --epochs 1 --batch-size 4 \
  --seed 42 --run-id wave5smoke \
  --data-dir data/yolo/long_sequence/yolo_dataset_long_wave4 \
  --output-dir /tmp/p1_decim_smoke_wave5 \
  --decim-factor 4 --native-length 65536 \
  --decim-segment-length 16384 --num-workers 0 --no-wandb

../P0/venv/bin/python -m detseg.run_decim_sweep --aggregate-only \
  --output-dir /tmp/p1_decim_smoke_wave5
```

## Wave 6 - Pre-Training Integrity Gate

Purpose: make the audit repeatable and enforceable before expensive training.

Implementation status: completed on 2026-05-07. Added
`python -m detseg.preflight_data_gate`, wired it into detection and
segmentation training with `--data-audit warn` as the default, and exposed
strict/warn/off forwarding in the benchmark orchestrators.

### Problems Addressed

- Future silent YAML drift.
- Future label width regressions.
- Future train/val/test distribution shifts hidden by aggregate stats.
- Future long-sequence modulation or join regressions.

### Steps

1. Add a dedicated audit CLI.
   - Entry point: `python -m detseg.preflight_data_gate`.
   - Inputs: one or more dataset roots.
   - Modes: `report`, `strict`, `json`.
   - Output: Markdown and JSON summary.

2. Implement required audit layers.
   - Provenance: YAML keys, generation params, audit metadata.
   - Structure: signal/label pairing, label rows, bounds, NaN/Inf, lengths.
   - Signal stats: mean, std, maxabs, RMS, peak-to-RMS, block-RMS CV.
   - Label quality: width distribution, labels near edges, events per signal.
   - Split integrity: YAML vs actual counts, train-only augmentation.
   - Long-sequence: manifest reconstruction, join jumps, edge/body RMS,
     source reuse.
   - Preprocessing: decimation mode and normalization compatibility.

3. Wire strict audit into training preflight.
   - Default: warning mode for existing datasets.
   - Optional CLI: `--data-audit strict`.
   - Fatal checks: missing pairs, invalid labels, NaN/Inf, bad lengths.
   - Configurable fatal checks: missing provenance, stale counts, very wide
     labels, long-sequence join thresholds.

4. Add smoke tests for the audit CLI.
   - Use `data/yolo/legacy/yolo_dataset_long_smoke` or a tiny fixture.
   - Include one negative fixture for malformed labels if practical.

### Acceptance Criteria

- A single command can reproduce the critical parts of the May 6 audit.
- Training can fail early on structural corruption.
- Generated audit JSON is stable enough for CI or W&B artefact logging.

Validation result:

- `removed legacy single-segment dataset --mode strict`: exits 1 due missing provenance, stale counts,
  and wide labels.
- `data/yolo/canonical/yolo_dataset_v3 --mode strict`: exits 0 and passes.
- `data/yolo/legacy/yolo_dataset_long --mode strict --decim-factor 4`: exits 1 due high join
  jump and edge/body RMS.
- `data/yolo/long_sequence/yolo_dataset_long_wave4 --mode strict --decim-factor 4`: exits 0 with
  inferred `decim_segment_length=16384`; only non-fatal metadata warnings
  remain because Wave 4 audit results are external rather than embedded.

### Suggested Checks

```bash
../P0/venv/bin/python -m detseg.preflight_data_gate --data-dir removed legacy single-segment dataset --mode strict
../P0/venv/bin/python -m detseg.preflight_data_gate --data-dir data/yolo/canonical/yolo_dataset_v3 --mode strict
../P0/venv/bin/python -m detseg.preflight_data_gate --data-dir data/yolo/legacy/yolo_dataset_long \
  --mode strict --decim-factor 4 --native-length 65536
../P0/venv/bin/python -m detseg.preflight_data_gate --data-dir data/yolo/long_sequence/yolo_dataset_long_wave4 \
  --mode strict --decim-factor 4 --native-length 65536
```

## Wave 7 - Regeneration And Benchmark Refresh

Purpose: rerun only after the data path is trustworthy.

Implementation status: started on 2026-05-07. The rerun boundary is documented
in `DECIMATION_RERUN_POLICY.md`, durable Wave 7 audit summaries were written
under `audit_reports/`, and a minimal D=4 strict decimation smoke rerun passed
via `python -m detseg.run_decim_sweep`.

### Problems Addressed

- Existing results may depend on legacy single-segment data, old long joins, or
  old global FFT decimation.
- Leaderboards need a clean provenance boundary.

### Steps

1. Generate final candidate datasets.
   - Single-segment: keep or regenerate v3 with strict audit.
   - Long-sequence: regenerate from trusted v3 source after Wave 4 fixes.

2. Run audit gates before training.
   - Save Markdown and JSON audit outputs beside the datasets or under a
     dedicated audit output directory.

3. Rerun narrow smoke training.
   - Detection smoke on `data/yolo/canonical/yolo_dataset_v3`.
   - Segmentation smoke on `data/yolo/canonical/yolo_dataset_v3`.
   - Long decimation smoke on regenerated long smoke dataset.

4. Rerun full affected benchmark matrix.
   - Single-segment benchmarks only if defaults or data changed.
   - Long-sequence D>1 sweeps must be rerun.
   - OOD and aggregation should be rerun after primary checkpoints refresh.

5. Regenerate aggregation and plots.
   - Ensure run JSONs include dataset status and decimation metadata.
   - Exclude legacy global FFT D>1 runs from primary leaderboard.

### Acceptance Criteria

- All primary results reference trusted dataset artefacts.
- Every result has enough metadata to identify generation and preprocessing.
- The leaderboard no longer mixes trusted reruns with legacy contaminated runs
  without labeling.

Current validation:

- `audit_reports/wave7_yolo_dataset_long_wave4_long_audit.json`: full strict
  long audit passes with join jump p95 0.164 and edge/body RMS p95 1.341.
- `audit_reports/wave7_yolo_dataset_long_wave4_preflight_d4.json`: D=4
  strict preflight infers `decim_segment_length=16384`; only non-fatal
  metadata warnings remain.
- `audit_reports/wave7_decim_d4_strict_smoke_summary.json`: D=4
  `fcn1d+yolo` smoke via `run_decim_sweep` records
  `dataset=data/yolo/long_sequence/yolo_dataset_long_wave4`, `decim_segment_length=16384`, and
  `test_mAP@0.5=0.175`.
- `audit_reports/wave7_fcn1d_decim_curve_summary.json`: bounded
  `fcn1d+yolo` curve over `D=1,2,4,8,16` passed with `--data-audit strict`.
  D>1 points record `decim_segment_length=16384`; D=1 records no decimation
  segment. One-epoch `test_mAP@0.5` values were D1 0.1225, D2 0.1619,
  D4 0.1750, D8 0.3125, D16 0.3255.
- `data/yolo/long_sequence/yolo_dataset_long_wave4_audited`: metadata-only symlinked view created from
  `data/yolo/long_sequence/yolo_dataset_long_wave4`. It embeds the measured long audit and parseable
  split counts. Full strict long audit passes and D=4 strict preflight status is
  `pass` without metadata warnings.
- D=4 training validation on `data/yolo/long_sequence/yolo_dataset_long_wave4_audited`: `fcn1d+yolo`
  smoke via `run_decim_sweep` passes with `--data-audit strict`. Compared with
  the prior D=4 `data/yolo/long_sequence/yolo_dataset_long_wave4` smoke, `decim_factor`,
  `decim_segment_length`, `native_length`, `input_length`, model size, and test
  metrics match; only `dataset` changes as intended.
- Full corrected rerun dry-run: 7 backbones x 5 decim factors x 1 seed = 35
  commands validated with `--data-dir data/yolo/long_sequence/yolo_dataset_long_wave4_audited`,
  `--data-audit strict`, `--skip-existing`, and output root
  `outputs/decimation/detseg_output_decim_wave7_audited`.
- Controlled probe rerun: `fcn1d,resnet1d` x `D=1,2,4,8,16` x seed 42 = 10
  one-epoch runs completed with `--data-audit strict` and output root
  `outputs/decimation/detseg_output_decim_wave7_audited_probe`. JSON validation found no dataset
  or decimation metadata errors.
- Full-axis compatibility probe: 7 backbones x `D=1,2,4,8,16` x seed 42 = 35
  one-epoch runs completed with `--data-audit strict` on
  `data/yolo/long_sequence/yolo_dataset_long_wave4_audited` and output root
  `outputs/decimation/detseg_output_decim_wave7_audited_probe`. JSON validation found no missing
  runs and no dataset, `native_length`, or `decim_segment_length` metadata
  violations. This validates runtime compatibility and preprocessing
  provenance for the full axis set, but not final 50-epoch benchmark quality.

### Suggested Checks

```bash
python -m detseg.run_all_detection \
  --backbones fcn1d,resnet1d,inception1d,tcn1d \
  --seeds 42,123,7 \
  --epochs 50 \
  --data-dir data/yolo/canonical/yolo_dataset_v3 \
  --wandb-offline

python -m detseg.run_all_segmentation \
  --models phasenet,ecg_delnet,ed_tcn,ms_tcn \
  --seeds 42,123,7 \
  --epochs 50 \
  --data-dir data/yolo/canonical/yolo_dataset_v3 \
  --wandb-offline

python -m detseg.run_all_ood \
  --detection-dir outputs/detection/detseg_output \
  --segmentation-dir outputs/segmentation/detseg_output_seg

python -m detseg.aggregate_leaderboard \
  --detection-dir outputs/detection/detseg_output \
  --segmentation-dir outputs/segmentation/detseg_output_seg \
  --output-dir outputs/combined/detseg_output_combined
```

## Problem-To-Wave Map

| Problem | Primary Wave | Follow-Up Wave |
|---|---:|---:|
| `removed legacy single-segment dataset` missing provenance | 0 | 2 |
| `removed legacy single-segment dataset` YAML/file count mismatch | 1 | 2, 6 |
| `removed legacy single-segment dataset` very wide labels | 1 | 3, 6 |
| Class-scale amplitude mixture | 1 | 6, 7 |
| Train-only augmentation distribution shift | 1 | 6 |
| Long-sequence join discontinuities | 4 | 5, 7 |
| Long-sequence block-RMS modulation | 4 | 6, 7 |
| Historical global FFT decimation leakage | 0 | 5, 7 |
| Source reuse amplification | 4 | 7 |
| Visualization/training preprocessing mismatch | 5 | 6, 7 |

## Priority Order

1. Wave 0: label current artefact trust status.
2. Wave 1: make `data/yolo/canonical/yolo_dataset_v3` canonical for single-segment work.
3. Wave 5: enforce chunked decimation metadata for any new long D>1 run.
4. Wave 4: regenerate smoother long-sequence datasets.
5. Wave 6: add repeatable audit CLI and training preflight.
6. Wave 7: rerun affected benchmark matrix.

Wave 2 and Wave 3 can run in parallel with early implementation work because
they mostly improve metadata and label-quality reporting.

## Residual Risks

- `data/yolo/canonical/yolo_dataset_v3` labels are detector-generated, not manual ground truth.
  Strong tracking ratios support them, but detector gate choices still define
  the annotation policy.
- Smoother long-sequence joins may change the benchmark task distribution. Old
  and new long-sequence results should not be compared without labeling the
  generation version.
- Per-signal normalization hides absolute amplitude scale during training. This
  is useful for robustness, but raw amplitude conclusions must always be
  reported per class and per split.
