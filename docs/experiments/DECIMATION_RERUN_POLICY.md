# Decimation Rerun Policy

Date: 2026-05-07

This policy separates historical long-sequence decimation results from the
Wave 7 rerun path.

## Primary Dataset

- Use `yolo_dataset_long_wave4_audited` for new primary long-sequence D>1
  decimation reruns. It symlinks the validated Wave 4 signals/labels and
  embeds the measured long audit in `dataset.yaml`.
- Keep `yolo_dataset_long_wave4` as the immutable generated artefact and
  fallback comparison root.
- Require the pre-training gate in strict mode for primary reruns:
  `--data-audit strict`.
- D>1 run JSONs must include:
  - `dataset=yolo_dataset_long_wave4_audited`
  - `native_length=65536`
  - `decim_factor`
  - `input_length`
  - `decim_segment_length=16384`

## Excluded Or Legacy Results

- Exclude old long-sequence D>1 runs without `decim_segment_length` from the
  primary leaderboard.
- If those runs are shown for historical context, label them
  `legacy_global_fft_decimation`.
- Results on `yolo_dataset_long` inherit the Wave 4 waveform-risk status and
  should not be mixed with `yolo_dataset_long_wave4` reruns.

## Comparable Reruns

Runs are comparable in the corrected D>1 matrix only when they share:

- dataset root: `yolo_dataset_long_wave4_audited` for new primary reruns, or
  `yolo_dataset_long_wave4` for the earlier Wave 5/Wave 7 validation smokes
  when explicitly labeled;
- source-segment chunked decimation: `decim_segment_length=16384`;
- the same native length convention: `native_length=65536`;
- explicit JSON provenance for dataset and preprocessing fields.

## Smoke Evidence

Wave 7 smoke rerun:

- command path: `python -m detseg.run_decim_sweep`;
- model/head: `fcn1d+yolo`;
- decimation: `D=4`, inferred chunk length `16384`;
- gate: `--data-audit strict`;
- output summary:
  `audit_reports/wave7_decim_d4_strict_smoke_summary.json`;
- audit reports:
  - `audit_reports/wave7_yolo_dataset_long_wave4_long_audit.json`
  - `audit_reports/wave7_yolo_dataset_long_wave4_preflight_d4.json`

Wave 7 bounded curve rerun:

- command path: `python -m detseg.run_decim_sweep`;
- model/head: `fcn1d+yolo`;
- decimations: `D=1,2,4,8,16`;
- gate: `--data-audit strict`;
- result summary:
  `audit_reports/wave7_fcn1d_decim_curve_summary.json`;
- validation: every D>1 JSON records `decim_segment_length=16384`; D=1
  records no decimation segment; all runs use `dataset=yolo_dataset_long_wave4`
  and `native_length=65536`.

Wave 7 audited metadata view:

- dataset root: `yolo_dataset_long_wave4_audited`;
- source data policy: YAML/manifest copied, split directories symlinked to
  `yolo_dataset_long_wave4`;
- full long audit:
  `audit_reports/wave7_yolo_dataset_long_wave4_audited_long_audit.json`;
- strict D=4 preflight:
  `audit_reports/wave7_yolo_dataset_long_wave4_audited_preflight_d4.json`;
- validation: strict preflight status `pass` with inferred
  `decim_segment_length=16384`.
- training validation: D=4 `fcn1d+yolo` smoke with `--data-audit strict`
  passes and matches the previous `yolo_dataset_long_wave4` D=4 smoke on all
  checked metrics except the expected `dataset` field.

## Recommended Full Rerun

```bash
../P0/venv/bin/python -m detseg.run_decim_sweep \
  --data-dir yolo_dataset_long_wave4_audited \
  --output-dir detseg_output_decim_wave7_audited \
  --data-audit strict \
  --data-audit-max-long-samples 8 \
  --decims 1,2,4,8,16 \
  --backbones fcn1d,resnet1d,inception1d,tcn1d,conv1d_gap,swin1d,convnext1d \
  --seeds 42 \
  --epochs 50 \
  --skip-existing \
  --wandb-offline
```

Use `--data-audit-max-long-samples 0` when a full preflight long-sequence audit
is required before every launched training run.

Dry-run evidence:

- `audit_reports/wave7_full_decim_sweep_dry_run.txt`
- matrix: 7 backbones x 5 decim factors x 1 seed = 35 runs
- output root: `detseg_output_decim_wave7_audited`

Probe evidence:

- `audit_reports/wave7_audited_probe_2backbone_summary.json`
- output root: `detseg_output_decim_wave7_audited_probe`
- matrix: `fcn1d,resnet1d` x `D=1,2,4,8,16` x seed 42 = 10 runs
- result: 10/10 completed; all D>1 JSONs record
  `decim_segment_length=16384`, D=1 records no decimation segment, and every
  run uses `dataset=yolo_dataset_long_wave4_audited`.

Full-axis compatibility probe:

- `audit_reports/wave7_audited_probe_fullaxes_summary.json`
- output root: `detseg_output_decim_wave7_audited_probe`
- matrix: 7 backbones x `D=1,2,4,8,16` x seed 42 = 35 one-epoch runs
- result: 35/35 completed with `--data-audit strict`; validation found no
  missing runs and no dataset, `native_length`, or `decim_segment_length`
  metadata violations.
- interpretation: this validates runtime compatibility and preprocessing
  provenance for the full axis set. It is not a final performance benchmark;
  the 50-epoch rerun should use the recommended full rerun command above with
  `--skip-existing` and a dedicated output root.

Production rerun monitoring:

- active production output root: `detseg_output_decim_wave7_audited`
- launch report: `audit_reports/wave7_full_rerun_50ep_launch.json`
- progress validation command:

```bash
../P0/venv/bin/python -m detseg.validate_decim_rerun \
  --runs-dir detseg_output_decim_wave7_audited/runs \
  --allow-partial \
  --strict \
  --json-out audit_reports/wave7_full_rerun_50ep_progress.json
```

Use the same command without `--allow-partial` after the service completes to
make missing runs fatal.
