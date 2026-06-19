#!/usr/bin/env python3
"""Map P1 long-sequence labels to event-level SNR estimates.

This tool is read-only. It bridges the P1 long-sequence dataset format and the
SNR threshold workflow by producing one row per retained YOLO event:

- long-sequence coordinates and class;
- source segment/source event provenance reconstructed from ``manifest.csv``;
- a local event SNR estimate computed on the generated long signal.

The local SNR is intentionally simple and reproducible:

``20 * log10(max(abs(event_samples)) / rms(non_event_samples))``

All label intervals in the long signal, optionally expanded by ``--noise-guard``,
are excluded from the noise pool. This is not a replacement for the particles2SNR
particle fitter, but it gives a stable event-level bridge for feasibility and
threshold-transfer checks on P1 long-sequence artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml


CLASS_NAMES = ["2um", "4um", "10um"]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return data


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _parse_int(value: str | None, default: int = 0) -> int:
    try:
        return int(float(value)) if value is not None else default
    except (TypeError, ValueError):
        return default


def _overlaps(left: int, right: int, start: int, end: int) -> bool:
    return left < end and right > start


def _parse_yolo_labels(path: Path, signal_len: int) -> list[dict[str, Any]]:
    labels: list[dict[str, Any]] = []
    if not path.is_file():
        return labels
    with path.open() as f:
        for line_idx, raw in enumerate(f):
            parts = raw.strip().split()
            if len(parts) != 3:
                continue
            try:
                class_id = int(parts[0])
                center = float(parts[1])
                width = float(parts[2])
            except ValueError:
                continue
            left = int(round((center - width / 2.0) * signal_len))
            right = int(round((center + width / 2.0) * signal_len))
            left = max(0, min(signal_len, left))
            right = max(0, min(signal_len, right))
            if right > left:
                labels.append({
                    "line_idx": line_idx,
                    "class_id": class_id,
                    "left": left,
                    "right": right,
                    "center_norm": center,
                    "width_norm": width,
                })
    return labels


def _source_paths(source_root: Path, split: str, stem: str) -> tuple[Path, Path]:
    return (
        source_root / split / "signals" / f"{stem}.npy",
        source_root / split / "labels" / f"{stem}.txt",
    )


def _read_saturation_intervals(path: Path) -> dict[tuple[str, str], list[tuple[int, int]]]:
    intervals: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    if not path.is_file():
        return intervals
    for row in _read_csv(path):
        split = row.get("split", "")
        source = row.get("source", "")
        action = row.get("action", "")
        if not split or not source or action.startswith("source_dropped"):
            continue
        start = _parse_int(row.get("start_sample"))
        end = _parse_int(row.get("end_sample"))
        if end > start:
            intervals[(split, source)].append((start, end))
    return intervals


def _expected_events_for_manifest(
    row: dict[str, str],
    *,
    source_root: Path,
    segment_len: int,
    long_len: int,
    noise_pad: int,
    saturation_by_source: dict[tuple[str, str], list[tuple[int, int]]],
) -> list[dict[str, Any]]:
    split = row["split"]
    source_files = [item for item in row["source_files"].split(";") if item]
    perm = [_parse_int(item) for item in row["perm_order"].split(",") if item != ""]
    expected: list[dict[str, Any]] = []

    for long_pos, source_idx in enumerate(perm):
        if source_idx >= len(source_files):
            continue
        source = source_files[source_idx]
        _sig_path, lbl_path = _source_paths(source_root, split, source)
        source_events = _parse_yolo_labels(lbl_path, segment_len)
        sat_intervals = saturation_by_source.get((split, source), [])
        for source_event_idx, event in enumerate(source_events):
            left = int(event["left"])
            right = int(event["right"])
            if right <= noise_pad or left >= segment_len - noise_pad:
                continue
            if left < noise_pad or right > segment_len - noise_pad:
                continue
            if any(_overlaps(left, right, start, end)
                   for start, end in sat_intervals):
                continue
            out_left = left + long_pos * segment_len
            out_right = right + long_pos * segment_len
            expected.append({
                "class_id": int(event["class_id"]),
                "left": out_left,
                "right": out_right,
                "source": source,
                "source_event_idx": source_event_idx,
                "source_left": left,
                "source_right": right,
                "long_segment_position": long_pos,
                "source_group_position": source_idx,
                "center_norm": (out_left + out_right) / (2.0 * long_len),
                "width_norm": (out_right - out_left) / float(long_len),
            })
    return expected


def _match_actual_to_expected(
    actual: list[dict[str, Any]],
    expected: list[dict[str, Any]],
    *,
    tolerance_samples: int,
) -> list[dict[str, Any]]:
    remaining = list(expected)
    matches: list[dict[str, Any]] = []
    for label in actual:
        best_idx = None
        best_delta = None
        for idx, exp in enumerate(remaining):
            if int(label["class_id"]) != int(exp["class_id"]):
                continue
            delta = max(abs(int(label["left"]) - int(exp["left"])),
                        abs(int(label["right"]) - int(exp["right"])))
            if best_delta is None or delta < best_delta:
                best_idx = idx
                best_delta = delta
        if best_idx is not None and best_delta is not None and best_delta <= tolerance_samples:
            exp = remaining.pop(best_idx)
            matches.append({**label, **{
                "source": exp["source"],
                "source_event_idx": exp["source_event_idx"],
                "source_left": exp["source_left"],
                "source_right": exp["source_right"],
                "long_segment_position": exp["long_segment_position"],
                "source_group_position": exp["source_group_position"],
                "match_delta_samples": int(best_delta),
                "provenance_status": "matched",
            }})
        else:
            matches.append({**label, **{
                "source": "",
                "source_event_idx": "",
                "source_left": "",
                "source_right": "",
                "long_segment_position": "",
                "source_group_position": "",
                "match_delta_samples": "",
                "provenance_status": "unmatched",
            }})
    return matches


def _noise_mask(length: int, labels: list[dict[str, Any]], guard: int) -> np.ndarray:
    mask = np.ones(length, dtype=bool)
    for label in labels:
        left = max(0, int(label["left"]) - guard)
        right = min(length, int(label["right"]) + guard)
        if right > left:
            mask[left:right] = False
    return mask


def _event_snr(signal: np.ndarray, label: dict[str, Any], noise: np.ndarray) -> dict[str, float]:
    left = int(label["left"])
    right = int(label["right"])
    event = signal[left:right].astype(np.float64)
    signal_peak = float(np.max(np.abs(event))) if event.size else 0.0
    noise_rms = float(np.sqrt(np.mean(np.square(noise.astype(np.float64))))) if noise.size else 0.0
    if noise_rms <= 0 or signal_peak <= 0:
        snr_linear = float("nan")
        snr_db = float("nan")
    else:
        snr_linear = signal_peak / noise_rms
        snr_db = 20.0 * math.log10(snr_linear)
    return {
        "signal_peak_abs": signal_peak,
        "noise_rms": noise_rms,
        "snr_linear": snr_linear,
        "snr_db": snr_db,
    }


def map_long_sequence_snr(
    dataset_dir: Path,
    *,
    noise_guard: int,
    match_tolerance_samples: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta = _load_yaml(dataset_dir / "dataset.yaml")
    generation = meta.get("generation_params", {})
    lengths = meta.get("signal_lengths", {})
    source_root = Path(generation.get("source_dataset", ""))
    segment_len = int(generation.get("segment_len") or lengths.get("source_segment") or 0)
    nseq = int(generation.get("nseq") or 0)
    long_len = int(lengths.get("long_sequence") or segment_len * nseq)
    noise_pad = int(generation.get("noise_pad") or 0)
    if segment_len <= 0 or long_len <= 0 or not source_root.is_dir():
        raise ValueError("dataset.yaml does not contain usable source/length metadata")

    manifest_rows = _read_csv(dataset_dir / "manifest.csv")
    saturation_by_source = _read_saturation_intervals(dataset_dir / "saturation_audit.csv")
    rows: list[dict[str, Any]] = []
    unmatched = 0

    for manifest_row in manifest_rows:
        split = manifest_row["split"]
        long_id = manifest_row["long_id"]
        signal_path = dataset_dir / split / "signals" / f"{long_id}.npy"
        label_path = dataset_dir / split / "labels" / f"{long_id}.txt"
        signal = np.load(signal_path)
        actual_labels = _parse_yolo_labels(label_path, long_len)
        expected = _expected_events_for_manifest(
            manifest_row,
            source_root=source_root,
            segment_len=segment_len,
            long_len=long_len,
            noise_pad=noise_pad,
            saturation_by_source=saturation_by_source,
        )
        matched_labels = _match_actual_to_expected(
            actual_labels,
            expected,
            tolerance_samples=match_tolerance_samples,
        )
        noise = signal[_noise_mask(len(signal), actual_labels, noise_guard)]
        for label in matched_labels:
            if label["provenance_status"] != "matched":
                unmatched += 1
            snr = _event_snr(signal, label, noise)
            class_id = int(label["class_id"])
            rows.append({
                "split": split,
                "long_id": long_id,
                "label_line": int(label["line_idx"]),
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id),
                "left_sample": int(label["left"]),
                "right_sample": int(label["right"]),
                "width_samples": int(label["right"]) - int(label["left"]),
                "source": label["source"],
                "source_event_idx": label["source_event_idx"],
                "source_left": label["source_left"],
                "source_right": label["source_right"],
                "long_segment_position": label["long_segment_position"],
                "source_group_position": label["source_group_position"],
                "provenance_status": label["provenance_status"],
                "match_delta_samples": label["match_delta_samples"],
                **snr,
            })

    class_counts = Counter(row["class_name"] for row in rows)
    finite_snr = [
        float(row["snr_db"]) for row in rows
        if isinstance(row["snr_db"], float) and math.isfinite(row["snr_db"])
    ]
    summary = {
        "dataset_dir": str(dataset_dir),
        "source_dataset": str(source_root),
        "events": len(rows),
        "unmatched_events": unmatched,
        "class_counts": dict(class_counts),
        "noise_guard": noise_guard,
        "match_tolerance_samples": match_tolerance_samples,
        "snr_db": {
            "finite": len(finite_snr),
            "mean": float(np.mean(finite_snr)) if finite_snr else None,
            "std": float(np.std(finite_snr)) if finite_snr else None,
            "min": float(np.min(finite_snr)) if finite_snr else None,
            "max": float(np.max(finite_snr)) if finite_snr else None,
        },
        "method": "long_local_peak_abs_over_non_event_rms",
        "limitations": [
            "Local SNR is computed on generated long signals, not by the particles2SNR particle fitter.",
            "Use this as a transfer/feasibility bridge until P1 predictions are available.",
        ],
    }
    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Map P1 long-sequence labels to event-level SNR estimates."
    )
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--noise-guard", type=int, default=300)
    parser.add_argument("--match-tolerance-samples", type=int, default=2)
    args = parser.parse_args()

    rows, summary = map_long_sequence_snr(
        args.dataset_dir,
        noise_guard=args.noise_guard,
        match_tolerance_samples=args.match_tolerance_samples,
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split", "long_id", "label_line", "class_id", "class_name",
        "left_sample", "right_sample", "width_samples",
        "source", "source_event_idx", "source_left", "source_right",
        "long_segment_position", "source_group_position",
        "provenance_status", "match_delta_samples",
        "signal_peak_abs", "noise_rms", "snr_linear", "snr_db",
    ]
    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with args.output_json.open("w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps({
        "events": summary["events"],
        "unmatched_events": summary["unmatched_events"],
        "class_counts": summary["class_counts"],
        "snr_db": summary["snr_db"],
        "csv": str(args.output_csv),
        "json": str(args.output_json),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
