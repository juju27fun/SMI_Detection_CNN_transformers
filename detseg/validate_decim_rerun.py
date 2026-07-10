"""Validate decimation rerun JSON metadata.

This is a non-destructive helper for long-running Wave 7 reruns. It checks
completed run JSONs without assuming the full matrix is finished.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_BACKBONES = (
    "fcn1d",
    "resnet1d",
    "inception1d",
    "tcn1d",
    "conv1d_gap",
    "swin1d",
    "convnext1d",
)
DEFAULT_DECIMS = (1, 2, 4, 8, 16)


def _parse_csv_str(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_csv_int(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.json")):
        with path.open() as f:
            row = json.load(f)
        row["_path"] = str(path)
        rows.append(row)
    return rows


def validate(args: argparse.Namespace) -> dict[str, Any]:
    rows = _load_runs(args.runs_dir)
    expected_backbones = _parse_csv_str(args.expected_backbones)
    expected_decims = _parse_csv_int(args.expected_decims)
    expected_pairs = {(b, d) for b in expected_backbones for d in expected_decims}

    seen: set[tuple[str | None, int | None]] = set()
    violations: list[dict[str, Any]] = []
    compact_rows: list[dict[str, Any]] = []

    for row in rows:
        path = row.get("_path")
        backbone = row.get("backbone")
        decim = row.get("decim_factor")
        seen.add((backbone, decim))
        compact = {
            "path": path,
            "run_tag": row.get("run_tag"),
            "dataset": row.get("dataset"),
            "backbone": backbone,
            "head": row.get("head"),
            "seed": row.get("seed"),
            "decim_factor": decim,
            "input_length": row.get("input_length"),
            "native_length": row.get("native_length"),
            "decim_segment_length": row.get("decim_segment_length"),
            "test_mAP@0.5": row.get("test_mAP@0.5"),
            "total_training_time_sec": row.get("total_training_time_sec"),
        }
        compact_rows.append(compact)

        checks = {
            "dataset": row.get("dataset") == args.dataset,
            "native_length": row.get("native_length") == args.native_length,
            "seed": row.get("seed") == args.seed,
        }
        if decim == 1:
            checks["d1_decim_segment_length"] = row.get("decim_segment_length") is None
        elif isinstance(decim, int) and decim > 1:
            checks["d_gt_1_decim_segment_length"] = (
                row.get("decim_segment_length") == args.decim_segment_length
            )
            checks["input_length"] = row.get("input_length") == args.native_length // decim
        else:
            checks["decim_factor"] = False

        for key, ok in checks.items():
            if not ok:
                violations.append(
                    {
                        "path": path,
                        "run_tag": row.get("run_tag"),
                        "field": key,
                        "value": row.get(key),
                    }
                )

    missing = sorted(expected_pairs - seen)
    report = {
        "runs_dir": str(args.runs_dir),
        "dataset": args.dataset,
        "expected_runs": len(expected_pairs),
        "completed_runs": len(rows),
        "allow_partial": args.allow_partial,
        "missing_runs": [
            {"backbone": backbone, "decim_factor": decim} for backbone, decim in missing
        ],
        "metadata_violations": violations,
        "rows": sorted(
            compact_rows,
            key=lambda item: (str(item.get("backbone")), int(item.get("decim_factor") or 0)),
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate decimation rerun JSON metadata without mutating outputs."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("artifacts/SMI_Detection_CNN_transformers/decimation/detseg_output_decim_wave7_audited/runs"),
    )
    parser.add_argument("--dataset", default="datasets/processed/yolo-long-wave4/v1")
    parser.add_argument("--native-length", type=int, default=65536)
    parser.add_argument("--decim-segment-length", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--expected-backbones",
        default=",".join(DEFAULT_BACKBONES),
    )
    parser.add_argument(
        "--expected-decims",
        default=",".join(str(item) for item in DEFAULT_DECIMS),
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Do not fail solely because expected runs are still missing.",
    )
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    report = validate(args)
    text = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n")
    print(text)

    has_missing = bool(report["missing_runs"])
    has_violations = bool(report["metadata_violations"])
    if args.strict and (has_violations or (has_missing and not args.allow_partial)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
