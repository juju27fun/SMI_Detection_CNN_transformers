"""Strict non-destructive audit for the registered Z8 Wave8-like release format."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from detseg.data.z8_wave8like import load_join_guard_geometry


FORMAT = "yolo-1d-long-sequence-z8-wave8like-development"


def _issue(severity: str, code: str, message: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "message": message}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_labels(path: Path) -> list[tuple[int, float, float]]:
    labels: list[tuple[int, float, float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) != 3:
            raise ValueError(f"expected 3 label fields in {path}")
        label = (int(parts[0]), float(parts[1]), float(parts[2]))
        cid, center, width = label
        left, right = center - width / 2.0, center + width / 2.0
        if cid not in {0, 1, 2} or width <= 0 or left < 0 or right > 1:
            raise ValueError(f"invalid label row in {path}: {raw!r}")
        labels.append(label)
    return labels


def audit_z8_wave8like_reference(
    data_dir: str | Path,
    *,
    max_samples_per_split: int | None = None,
) -> dict[str, Any]:
    root = Path(data_dir)
    issues: list[dict[str, str]] = []
    required = (
        "dataset.yaml",
        "dataset-contract.json",
        "dataset-manifest.json",
        "manifest.csv",
        "release_manifest.json",
    )
    for name in required:
        if not (root / name).is_file():
            issues.append(_issue("error", "missing_support_file", f"missing {name}"))
    if issues:
        return {
            "dataset": str(root),
            "format": FORMAT,
            "status": "fail",
            "issues": issues,
        }

    meta = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8")) or {}
    contract = json.loads((root / "dataset-contract.json").read_text(encoding="utf-8"))
    manifest_meta = json.loads((root / "dataset-manifest.json").read_text(encoding="utf-8"))
    release = json.loads((root / "release_manifest.json").read_text(encoding="utf-8"))
    geometry = load_join_guard_geometry(root)
    if meta.get("format") != FORMAT:
        issues.append(_issue("error", "bad_format", f"expected format {FORMAT}"))
    if (
        meta.get("development_only") is not True
        or meta.get("sealed_test_accessed") is not False
        or contract.get("development_only") is not True
        or contract.get("sealed_test_accessed") is not False
        or contract.get("splits") != ["train", "val"]
    ):
        issues.append(_issue("error", "bad_development_scope", "dataset must be train/val-only with sealed test"))
    if release.get("status") != "immutable_development_reference":
        issues.append(_issue("error", "bad_release_status", "release is not an immutable development reference"))
    if manifest_meta.get("audit", {}).get("status") != "pass":
        issues.append(_issue("error", "candidate_audit_failed", "candidate manifest audit did not pass"))
    if geometry is None:
        issues.append(_issue("error", "missing_join_geometry", "dataset.yaml lacks valid join geometry"))
        return {
            "dataset": str(root),
            "format": FORMAT,
            "status": "fail",
            "issues": issues,
        }

    with (root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows_by_split = {
        split: [row for row in rows if row.get("split") == split]
        for split in ("train", "val")
    }
    split_reports: dict[str, Any] = {}
    sources_by_split: dict[str, set[str]] = {}
    total_guard_overlaps = 0
    total_events = 0
    for split in ("train", "val"):
        signal_paths = sorted((root / split / "signals").glob("*.npy"))
        label_paths = sorted((root / split / "labels").glob("*.txt"))
        signals = {path.stem: path for path in signal_paths}
        labels = {path.stem: path for path in label_paths}
        manifest_rows = rows_by_split[split]
        manifest_ids = {row["long_id"] for row in manifest_rows}
        if len(manifest_ids) != len(manifest_rows):
            issues.append(_issue("error", "duplicate_long_id", f"{split}: duplicate long_id"))
        if set(signals) != manifest_ids or set(labels) != manifest_ids:
            issues.append(_issue("error", "pair_manifest_mismatch", f"{split}: signal/label/manifest IDs differ"))
        sources = {
            source
            for row in manifest_rows
            for source in row.get("source_ids", "").split(";")
            if source
        }
        sources_by_split[split] = sources
        event_count = 0
        guard_overlaps = 0
        invalid_labels = 0
        for stem, label_path in labels.items():
            try:
                parsed = _read_labels(label_path)
            except (ValueError, OSError):
                invalid_labels += 1
                continue
            event_count += len(parsed)
            for _, center, width in parsed:
                left = (center - width / 2.0) * geometry.input_length
                right = (center + width / 2.0) * geometry.input_length
                if any(
                    left < boundary + geometry.guard_samples_per_side
                    and right > boundary - geometry.guard_samples_per_side
                    for boundary in geometry.boundaries
                ):
                    guard_overlaps += 1
        if invalid_labels:
            issues.append(_issue("error", "invalid_labels", f"{split}: {invalid_labels} invalid label files"))
        if guard_overlaps:
            issues.append(_issue("error", "labels_intersect_guards", f"{split}: {guard_overlaps} events intersect guards"))

        row_by_id = {row["long_id"]: row for row in manifest_rows}
        sample_paths = signal_paths[:max_samples_per_split] if max_samples_per_split else signal_paths
        nonfinite = 0
        bad_lengths = 0
        hash_errors = 0
        for signal_path in sample_paths:
            signal = np.load(signal_path, mmap_mode="r")
            nonfinite += int(not np.isfinite(signal).all())
            bad_lengths += int(signal.ndim != 1 or signal.size != geometry.input_length)
            row = row_by_id[signal_path.stem]
            hash_errors += int(_sha256(signal_path) != row["signal_sha256"])
            hash_errors += int(_sha256(labels[signal_path.stem]) != row["label_sha256"])
        if nonfinite:
            issues.append(_issue("error", "nonfinite_signals", f"{split}: {nonfinite} sampled signals are non-finite"))
        if bad_lengths:
            issues.append(_issue("error", "bad_signal_length", f"{split}: {bad_lengths} sampled signals have bad shape"))
        if hash_errors:
            issues.append(_issue("error", "sample_hash_mismatch", f"{split}: {hash_errors} sampled payload hashes differ"))
        split_reports[split] = {
            "manifest_rows": len(manifest_rows),
            "signals": len(signal_paths),
            "labels": len(label_paths),
            "events": event_count,
            "background_signals": sum(path.stat().st_size == 0 for path in label_paths),
            "unique_sources": len(sources),
            "audited_signal_hashes": len(sample_paths),
            "guard_overlaps": guard_overlaps,
        }
        total_events += event_count
        total_guard_overlaps += guard_overlaps

    cross_split_sources = sources_by_split["train"] & sources_by_split["val"]
    if cross_split_sources:
        issues.append(_issue("error", "cross_split_sources", f"{len(cross_split_sources)} source IDs cross train/val"))
    audit_contract = manifest_meta.get("audit", {})
    expected_rows = {
        split: sum(
            int(value)
            for value in audit_contract.get("row_counts", {}).get(split, {}).values()
        )
        for split in ("train", "val")
    }
    observed_rows = {split: report["manifest_rows"] for split, report in split_reports.items()}
    if observed_rows != expected_rows:
        issues.append(_issue("error", "row_count_mismatch", f"expected {expected_rows}, got {observed_rows}"))
    expected_events = {
        split: sum(
            int(value)
            for value in audit_contract.get("event_counts", {}).get(split, {}).values()
        )
        for split in ("train", "val")
    }
    observed_events = {split: report["events"] for split, report in split_reports.items()}
    if observed_events != expected_events:
        issues.append(_issue("error", "event_count_mismatch", f"expected {expected_events}, got {observed_events}"))

    return {
        "dataset": str(root),
        "format": FORMAT,
        "status": "fail" if any(issue["severity"] == "error" for issue in issues) else "pass",
        "development_only": True,
        "sealed_test_accessed": False,
        "geometry": geometry.to_dict(),
        "splits": split_reports,
        "total_events": total_events,
        "events_intersecting_guards": total_guard_overlaps,
        "cross_split_source_ids": len(cross_split_sources),
        "issues": issues,
    }
