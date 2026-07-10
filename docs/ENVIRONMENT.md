# Environment and validation

The parent workspace owns the only environment. From its root:

```bash
.venv/bin/python -m pip install -e SMI_Detection_CNN_transformers
.venv/bin/python -m pytest -q SMI_Detection_CNN_transformers/detseg/tests
.venv/bin/python -m detseg.run_all_detection --aggregate-only \
  --output-dir /tmp/p1-no-runs-detection
```

Optional dependencies are declared as `onnx`, `viz`, and `revision` extras in
`pyproject.toml`. Install them into the root `.venv`; do not create a nested
environment.
