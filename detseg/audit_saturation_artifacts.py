#!/usr/bin/env python3
"""Audit P1 long-sequence saturation and join-unsafe artifacts.

This post-generation audit is read-only. It verifies that retained YOLO labels
do not overlap:

- source saturation intervals recorded in ``saturation_audit.csv`` and mapped
  through ``manifest.csv`` into long-sequence coordinates;
- per-segment edge padding regions introduced by ``--noise-pad``.
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import yaml


def read_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_labels(path, signal_len):
    labels = []
    if not os.path.isfile(path):
        return labels
    with open(path) as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            cid = parse_int(parts[0])
            center = parse_float(parts[1])
            width = parse_float(parts[2])
            left = int(round((center - width / 2.0) * signal_len))
            right = int(round((center + width / 2.0) * signal_len))
            left = max(0, min(signal_len, left))
            right = max(0, min(signal_len, right))
            if right > left:
                labels.append({
                    "line_idx": line_idx,
                    "class_id": cid,
                    "left": left,
                    "right": right,
                })
    return labels


def overlaps(left, right, start, end):
    return left < end and right > start


def build_saturation_intervals(audit_rows):
    intervals = defaultdict(list)
    for row in audit_rows:
        split = row.get("split", "")
        source = row.get("source", "")
        action = row.get("action", "")
        if not split or not source:
            continue
        # Dropped sources are not present in generated manifests. Keep rows in
        # counts, but only reported/replaced/masked intervals can overlap a
        # retained long-sequence label.
        if action.startswith("source_dropped"):
            continue
        start = parse_int(row.get("start_sample"))
        end = parse_int(row.get("end_sample"))
        if end > start:
            intervals[(split, source)].append((start, end, action))
    return intervals


def long_unsafe_intervals(manifest_row, sat_by_source, segment_len, noise_pad):
    source_files = [
        item for item in manifest_row.get("source_files", "").split(";")
        if item
    ]
    perm = [
        parse_int(item)
        for item in manifest_row.get("perm_order", "").split(",")
        if item != ""
    ]
    split = manifest_row.get("split", "")
    intervals = []

    for long_pos, source_pos in enumerate(perm):
        if source_pos >= len(source_files):
            continue
        source = source_files[source_pos]
        offset = long_pos * segment_len
        if noise_pad > 0:
            intervals.append({
                "kind": "join_padding",
                "source": source,
                "start": offset,
                "end": min(offset + noise_pad, offset + segment_len),
            })
            intervals.append({
                "kind": "join_padding",
                "source": source,
                "start": max(offset, offset + segment_len - noise_pad),
                "end": offset + segment_len,
            })
        for start, end, action in sat_by_source.get((split, source), []):
            intervals.append({
                "kind": "saturation",
                "source": source,
                "start": offset + start,
                "end": offset + end,
                "action": action,
            })
    return intervals


def audit_dataset(dataset_dir):
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    manifest_path = os.path.join(dataset_dir, "manifest.csv")
    audit_path = os.path.join(dataset_dir, "saturation_audit.csv")
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"Missing dataset.yaml under {dataset_dir}")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Missing manifest.csv under {dataset_dir}")

    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    generation = meta.get("generation_params", {})
    segment_len = int(generation.get("segment_len") or meta["signal_lengths"]["source_segment"])
    nseq = int(generation.get("nseq") or 1)
    long_len = int(meta.get("signal_lengths", {}).get("long_sequence") or segment_len * nseq)
    noise_pad = int(generation.get("noise_pad") or 0)

    manifest_rows = read_csv(manifest_path)
    sat_rows = read_csv(audit_path)
    sat_by_source = build_saturation_intervals(sat_rows)
    issues = []
    checked_labels = 0
    checked_unsafe = 0

    for row in manifest_rows:
        split = row.get("split", "")
        long_id = row.get("long_id", "")
        labels_path = os.path.join(dataset_dir, split, "labels", long_id + ".txt")
        labels = load_labels(labels_path, long_len)
        unsafe = long_unsafe_intervals(row, sat_by_source, segment_len, noise_pad)
        checked_labels += len(labels)
        checked_unsafe += len(unsafe)
        for label in labels:
            for interval in unsafe:
                if overlaps(label["left"], label["right"], interval["start"], interval["end"]):
                    issues.append({
                        "split": split,
                        "long_id": long_id,
                        "label_line": label["line_idx"],
                        "class_id": label["class_id"],
                        "label_left": label["left"],
                        "label_right": label["right"],
                        "unsafe_kind": interval["kind"],
                        "unsafe_source": interval["source"],
                        "unsafe_start": interval["start"],
                        "unsafe_end": interval["end"],
                    })

    expected = meta.get("audit_results", {}).get("saturation", {})
    reported_drops = int(expected.get("dropped_events", 0) or 0)
    audit_drops = sum(parse_int(row.get("dropped_events")) for row in sat_rows)
    counter_mismatches = []
    if reported_drops != audit_drops:
        counter_mismatches.append({
            "field": "dropped_events",
            "dataset_yaml": reported_drops,
            "saturation_audit_csv": audit_drops,
        })

    return {
        "dataset_dir": os.path.abspath(dataset_dir),
        "manifest_rows": len(manifest_rows),
        "saturation_audit_rows": len(sat_rows),
        "checked_labels": checked_labels,
        "checked_unsafe_intervals": checked_unsafe,
        "overlap_issues": issues,
        "counter_mismatches": counter_mismatches,
        "ok": not issues and not counter_mismatches,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Audit generated P1 labels against saturation/join unsafe intervals."
    )
    parser.add_argument("dataset_dir")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--strict", action="store_true",
                        help="Exit non-zero if any overlap/counter issue is found")
    args = parser.parse_args()

    report = audit_dataset(args.dataset_dir)
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(report, f, indent=2)
    print(json.dumps({
        "ok": report["ok"],
        "manifest_rows": report["manifest_rows"],
        "saturation_audit_rows": report["saturation_audit_rows"],
        "checked_labels": report["checked_labels"],
        "checked_unsafe_intervals": report["checked_unsafe_intervals"],
        "overlap_issues": len(report["overlap_issues"]),
        "counter_mismatches": len(report["counter_mismatches"]),
    }, indent=2))
    if args.strict and not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
