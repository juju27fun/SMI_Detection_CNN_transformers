# Canonical detection/segmentation inputs and artifacts

| Role | Registered dataset |
| --- | --- |
| Baseline single-segment YOLO | `yolo-v3@v1` |
| Source-named baseline | `yolo-v3-source-named@v1` |
| Active dual-clean four-class source | `particles2snr-f-dual-clean-c1-yolo-4class@v1` |
| Active dual-clean three-class view | `particles2snr-f-dual-clean-c1-yolo-3class@v1` |
| Validated Wave 4 long sequence | `yolo-long-wave4@v1` |
| Wave 8 post-bandpass reference | `yolo-long-wave8-postbandpass@v1` |

Resolve these through the workspace CLI. Results belong under
`artifacts/SMI_Detection_CNN_transformers/<task>/<run-id>` and require a valid
`run.json` before use as paper evidence. Legacy path tables in `docs/archive/`
are historical records, not aliases.
