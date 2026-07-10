# P1 Environment

Use an isolated Python environment from the P1 root.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
```

Optional extras:

```bash
python -m pip install -e '.[onnx]'
python -m pip install -e '.[viz]'
python -m pip install -e '.[revision]'
```

Validation commands:

```bash
python -m pytest --collect-only
python detseg/tests/test_event_detection.py
python -m detseg.run_all_detection --aggregate-only --output-dir /tmp/p1_no_runs_detection
python -m detseg.run_all_segmentation --aggregate-only --output-dir /tmp/p1_no_runs_segmentation
python -m detseg.run_decim_sweep --aggregate-only --output-dir /tmp/p1_no_runs_decim
```

When `torch` is installed, run the smoke checks that exercise model code:

```bash
python -m detseg.tests.smoke_seg
python -m detseg.tests.smoke_ood
python -m detseg.tests.smoke_train --epochs 1 --batch-size 2 --num-workers 0 --data-dir data/yolo/canonical/yolo_dataset_v3
```
