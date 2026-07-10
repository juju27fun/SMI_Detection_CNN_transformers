# SMI Detection CNN Transformers

Supervised 1D event detection and segmentation. The importable implementation
lives in `detseg/`; supporting CLIs are grouped under `scripts/`.

## Workspace contract

- Environment: `../.venv`
- Registered training data: `../datasets/processed/`
- Run artifacts: `../artifacts/SMI_Detection_CNN_transformers/`
- Shared caches: `../.cache/`

The active four-class source is
`particles2snr-f-dual-clean-c1-yolo-4class@v1`; resolve it with the workspace
CLI instead of relying on project-local aliases.

## Development

From the workspace root:

```bash
.venv/bin/python -m pip install -e SMI_Detection_CNN_transformers
.venv/bin/python -m pytest -q SMI_Detection_CNN_transformers/detseg/tests
.venv/bin/python -m detseg.train_detection --help
.venv/bin/python -m detseg.train_segmentation --help
```

Direct all `--output-dir` values to
`artifacts/SMI_Detection_CNN_transformers/<task>/<run-id>/`. Historical output
and dataset notes remain in `docs/archive/`; they are not current paths.
