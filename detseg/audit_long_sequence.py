"""Non-destructive audit for generated long-sequence YOLO datasets."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml


SPLITS = ("train", "val", "test")
EPS = 1e-12


def _issue(severity: str, code: str, message: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "message": message}


def _percentiles(values: list[float], qs: tuple[float, ...] = (50, 95, 99)) -> dict[str, float | None]:
    if not values:
        return {f"p{int(q)}": None for q in qs}
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{int(q)}": float(np.percentile(arr, q)) for q in qs}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return data


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _parse_int(value: str | None, default: int = 0) -> int:
    try:
        return int(float(value)) if value is not None else default
    except (TypeError, ValueError):
        return default


def _overlaps(left: int, right: int, start: int, end: int) -> bool:
    return left < end and right > start


def _read_saturation_intervals(path: Path) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Return kept-source unsafe intervals keyed by (split, source stem)."""
    intervals: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    if not path.is_file():
        return intervals
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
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


def _parse_label_file(path: Path, signal_len: int) -> list[tuple[int, int, int]]:
    events: list[tuple[int, int, int]] = []
    if not path.is_file() or path.stat().st_size == 0:
        return events
    with path.open("r") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                continue
            try:
                cid = int(parts[0])
                center = float(parts[1])
                width = float(parts[2])
            except ValueError:
                continue
            left = int(round((center - width / 2.0) * signal_len))
            right = int(round((center + width / 2.0) * signal_len))
            left = max(0, min(signal_len, left))
            right = max(0, min(signal_len, right))
            if right > left:
                events.append((cid, left, right))
    return events


def _source_paths(source_root: Path, split: str, stem: str) -> tuple[Path, Path]:
    return (
        source_root / split / "signals" / f"{stem}.npy",
        source_root / split / "labels" / f"{stem}.txt",
    )


def _manifest_source_files(row: dict[str, str]) -> list[str]:
    value = row.get("source_files") or row.get("source_ids") or ""
    return [item for item in value.split(";") if item]


def _manifest_permutation(row: dict[str, str]) -> list[int]:
    value = row.get("perm_order") or row.get("permutation") or ""
    return [int(item) for item in value.split(",") if item != ""]


def _resolve_registered_source(generation: dict[str, Any]) -> Path:
    """Resolve either legacy path metadata or a registered parent dataset ID."""

    legacy = generation.get("source_dataset")
    if legacy:
        candidate = Path(str(legacy))
        if candidate.is_dir():
            return candidate

    registered = str(generation.get("source_dataset_id") or "")
    if registered:
        dataset_id, separator, version = registered.partition("@")
        try:
            from internship_workspace.config import Workspace
            from internship_workspace.datasets import resolve_path, select_record

            workspace = Workspace.load()
            record = select_record(workspace, dataset_id, version if separator else None)
            return resolve_path(workspace, record)
        except Exception:
            # The caller reports a precise missing-source issue below. Keeping
            # this audit importable in the standalone project is intentional.
            pass
    return Path(str(legacy)) if legacy else Path("/__unresolved_registered_dataset__")


@lru_cache(maxsize=4096)
def _load_source_signal(path: str) -> np.ndarray:
    return np.load(path)


@lru_cache(maxsize=4096)
def _load_source_events(path: str, signal_len: int) -> tuple[tuple[int, int, int], ...]:
    return tuple(_parse_label_file(Path(path), signal_len))


def _read_long_labels(path: Path) -> list[tuple[int, float, float]]:
    rows: list[tuple[int, float, float]] = []
    if not path.is_file() or path.stat().st_size == 0:
        return rows
    with path.open("r") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) != 3:
                continue
            try:
                rows.append((int(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    return rows


def _kept_source_events(
    events: tuple[tuple[int, int, int], ...],
    *,
    pad: int,
    segment_len: int,
    saturation_intervals: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int, int]]:
    kept: list[tuple[int, int, int]] = []
    saturation_intervals = saturation_intervals or []
    for cid, left, right in events:
        if right <= pad or left >= segment_len - pad:
            continue
        if left < pad or right > segment_len - pad:
            continue
        if any(_overlaps(left, right, start, end)
               for start, end in saturation_intervals):
            continue
        kept.append((cid, left, right))
    return kept


def _expected_long_labels(
    row: dict[str, str],
    *,
    source_root: Path,
    segment_len: int,
    long_len: int,
    noise_pad: int,
    saturation_by_source: dict[tuple[str, str], list[tuple[int, int]]] | None = None,
    allowed_class_ids: set[int] | None = None,
) -> list[tuple[int, float, float]]:
    source_files = _manifest_source_files(row)
    perm = _manifest_permutation(row)
    split = row["split"]
    saturation_by_source = saturation_by_source or {}

    expected: list[tuple[int, float, float]] = []
    for k, source_idx in enumerate(perm):
        stem = source_files[source_idx]
        _sig_path, lbl_path = _source_paths(source_root, split, stem)
        events = _load_source_events(str(lbl_path), segment_len)
        sat_intervals = saturation_by_source.get((split, stem), [])
        for cid, left, right in _kept_source_events(
            events,
            pad=noise_pad,
            segment_len=segment_len,
            saturation_intervals=sat_intervals,
        ):
            if allowed_class_ids is not None and cid not in allowed_class_ids:
                continue
            out_left = left + k * segment_len
            out_right = right + k * segment_len
            center = (out_left + out_right) / (2.0 * long_len)
            width = (out_right - out_left) / float(long_len)
            expected.append((cid, center, width))
    return expected


def _label_delta(
    expected: list[tuple[int, float, float]],
    actual: list[tuple[int, float, float]],
) -> tuple[bool, float]:
    if len(expected) != len(actual):
        return False, float("inf")
    max_delta = 0.0
    for exp, got in zip(expected, actual):
        if exp[0] != got[0]:
            return False, float("inf")
        max_delta = max(max_delta, abs(exp[1] - got[1]), abs(exp[2] - got[2]))
    return True, max_delta


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def _block_rms_cv(signal: np.ndarray, n_blocks: int) -> float:
    if n_blocks <= 1:
        return 0.0
    blocks = np.array_split(signal.astype(np.float64), n_blocks)
    rms_values = np.asarray([_rms(b) for b in blocks], dtype=np.float64)
    mean = float(np.mean(rms_values))
    if mean <= EPS:
        return 0.0
    return float(np.std(rms_values) / mean)


def _join_metrics(
    signal: np.ndarray,
    *,
    segment_len: int,
    nseq: int,
    window: int,
) -> tuple[list[float], list[float]]:
    diff = np.diff(signal.astype(np.float64))
    baseline = float(np.median(np.abs(diff))) + EPS
    jumps: list[float] = []
    edge_body_ratios: list[float] = []

    for i in range(1, nseq):
        b = i * segment_len
        if b <= 0 or b >= len(signal):
            continue
        jumps.append(float(abs(float(signal[b]) - float(signal[b - 1])) / baseline))

        left_body = signal[max(0, b - 2 * window): max(0, b - window)]
        edge = signal[max(0, b - window): min(len(signal), b + window)]
        right_body = signal[min(len(signal), b + window): min(len(signal), b + 2 * window)]
        body_rms_values = [v for v in (_rms(left_body), _rms(right_body)) if v > EPS]
        body = float(np.median(body_rms_values)) if body_rms_values else EPS
        edge_body_ratios.append(float(_rms(edge) / (body + EPS)))
    return jumps, edge_body_ratios


def _check_segment_interiors(
    row: dict[str, str],
    long_signal: np.ndarray,
    *,
    source_root: Path,
    segment_len: int,
    noise_pad: int,
    saturation_by_source: dict[tuple[str, str], list[tuple[int, int]]] | None = None,
) -> tuple[int, float]:
    source_files = _manifest_source_files(row)
    perm = _manifest_permutation(row)
    split = row["split"]
    saturation_by_source = saturation_by_source or {}
    mismatches = 0
    max_abs_delta = 0.0
    start = noise_pad
    end = segment_len - noise_pad
    if start >= end:
        return len(perm), float("inf")

    for k, source_idx in enumerate(perm):
        stem = source_files[source_idx]
        sig_path, _lbl_path = _source_paths(source_root, split, stem)
        source_signal = _load_source_signal(str(sig_path))
        long_slice = long_signal[k * segment_len + start: k * segment_len + end]
        source_slice = source_signal[start:end]
        if long_slice.shape != source_slice.shape:
            mismatches += 1
            max_abs_delta = float("inf")
            continue
        if long_slice.size:
            compare_mask = np.ones(long_slice.shape, dtype=bool)
            for sat_start, sat_end in saturation_by_source.get((split, stem), []):
                ov_start = max(start, sat_start)
                ov_end = min(end, sat_end)
                if ov_end > ov_start:
                    compare_mask[ov_start - start: ov_end - start] = False
            if np.any(compare_mask):
                delta = float(np.max(np.abs(
                    long_slice[compare_mask] - source_slice[compare_mask]
                )))
            else:
                delta = 0.0
        else:
            delta = 0.0
        max_abs_delta = max(max_abs_delta, delta)
        if delta > 1e-9:
            mismatches += 1
    return mismatches, max_abs_delta


def audit_long_sequence(
    data_dir: str | Path,
    *,
    strict: bool = False,
    max_samples_per_split: int | None = None,
    join_window: int | None = None,
    rms_blocks: int = 16,
    max_join_jump_p95: float = 20.0,
    max_edge_body_rms_p95: float = 3.0,
    max_block_rms_cv_median: float = 2.5,
) -> dict[str, Any]:
    root = Path(data_dir)
    yaml_path = root / "dataset.yaml"
    manifest_path = root / "manifest.csv"
    issues: list[dict[str, str]] = []

    if not yaml_path.is_file():
        return {"dataset": str(root), "status": "fail", "issues": [_issue("error", "missing_dataset_yaml", f"missing {yaml_path}")]}
    if not manifest_path.is_file():
        return {"dataset": str(root), "status": "fail", "issues": [_issue("error", "missing_manifest", f"missing {manifest_path}")]}

    meta = _load_yaml(yaml_path)
    generation = meta.get("generation_params") if isinstance(meta.get("generation_params"), dict) else {}
    lengths = meta.get("signal_lengths") if isinstance(meta.get("signal_lengths"), dict) else {}
    source_root = _resolve_registered_source(generation)
    segment_len = int(generation.get("segment_len") or lengths.get("source_segment") or 0)
    nseq = int(generation.get("nseq") or 0)
    noise_pad = int(generation.get("noise_pad") or 0)
    long_len = int(lengths.get("long_sequence") or (segment_len * nseq))
    post_concat_bandpass = generation.get("post_concat_bandpass")
    post_concat_bandpass = (
        post_concat_bandpass
        if isinstance(post_concat_bandpass, dict)
        else {"enabled": False}
    )
    source_interiors_preserved = not bool(post_concat_bandpass.get("enabled"))
    raw_allowed_class_ids = generation.get("label_class_ids")
    allowed_class_ids = (
        {int(value) for value in raw_allowed_class_ids}
        if isinstance(raw_allowed_class_ids, list)
        else None
    )
    if not source_root.is_dir():
        issues.append(_issue("error", "missing_source_dataset", f"source dataset not found: {source_root}"))
    if segment_len <= 0 or nseq <= 1 or long_len <= 0:
        issues.append(_issue("error", "bad_long_metadata", "missing or invalid segment_len/nseq/long_sequence"))
    window = int(join_window or max(noise_pad, 1))

    manifest_rows = _read_manifest(manifest_path)
    saturation_by_source = _read_saturation_intervals(root / "saturation_audit.csv")
    rows_by_split: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    for row in manifest_rows:
        rows_by_split.setdefault(row.get("split", ""), []).append(row)

    split_reports: dict[str, Any] = {}
    all_jumps: list[float] = []
    all_edge_body: list[float] = []
    all_rmscv: list[float] = []
    source_reuse: Counter[str] = Counter()
    total_label_errors = 0
    total_interior_mismatches = 0
    max_label_delta = 0.0
    max_interior_delta = 0.0

    for split in SPLITS:
        signal_files = sorted((root / split / "signals").glob("*.npy"))
        label_files = sorted((root / split / "labels").glob("*.txt"))
        rows = rows_by_split.get(split, [])
        rows_to_audit = rows[:max_samples_per_split] if max_samples_per_split else rows
        signal_by_stem = {p.stem: p for p in signal_files}
        label_by_stem = {p.stem: p for p in label_files}

        if len(rows) != len(signal_files):
            issues.append(_issue("error", "manifest_signal_count_mismatch", f"{split}: manifest {len(rows)} != signals {len(signal_files)}"))
        if len(label_files) != len(signal_files):
            issues.append(_issue("error", "signal_label_count_mismatch", f"{split}: labels {len(label_files)} != signals {len(signal_files)}"))

        jumps: list[float] = []
        edge_body: list[float] = []
        rmscv: list[float] = []
        label_errors = 0
        interior_mismatches = 0
        split_max_label_delta = 0.0
        split_max_interior_delta = 0.0

        for row in rows_to_audit:
            long_id = row["long_id"]
            sig_path = signal_by_stem.get(long_id)
            lbl_path = label_by_stem.get(long_id)
            if sig_path is None or lbl_path is None:
                label_errors += 1
                continue

            long_signal = np.load(sig_path)
            if len(long_signal) != long_len:
                issues.append(_issue("error", "bad_long_signal_length", f"{split}/{long_id}: length {len(long_signal)} != {long_len}"))
            actual_labels = _read_long_labels(lbl_path)
            expected_labels = _expected_long_labels(
                row,
                source_root=source_root,
                segment_len=segment_len,
                long_len=long_len,
                noise_pad=noise_pad,
                saturation_by_source=saturation_by_source,
                allowed_class_ids=allowed_class_ids,
            )
            ok, delta = _label_delta(expected_labels, actual_labels)
            split_max_label_delta = max(split_max_label_delta, delta)
            if not ok or delta > 1e-5:
                label_errors += 1

            if source_interiors_preserved:
                mismatches, interior_delta = _check_segment_interiors(
                    row,
                    long_signal,
                    source_root=source_root,
                    segment_len=segment_len,
                    noise_pad=noise_pad,
                    saturation_by_source=saturation_by_source,
                )
                interior_mismatches += mismatches
                split_max_interior_delta = max(split_max_interior_delta, interior_delta)

            sample_jumps, sample_edge_body = _join_metrics(
                long_signal,
                segment_len=segment_len,
                nseq=nseq,
                window=window,
            )
            jumps.extend(sample_jumps)
            edge_body.extend(sample_edge_body)
            rmscv.append(_block_rms_cv(long_signal, rms_blocks))
            for src in _manifest_source_files(row):
                source_reuse[f"{split}/{src}"] += 1

        total_label_errors += label_errors
        total_interior_mismatches += interior_mismatches
        max_label_delta = max(max_label_delta, split_max_label_delta)
        max_interior_delta = max(max_interior_delta, split_max_interior_delta)
        all_jumps.extend(jumps)
        all_edge_body.extend(edge_body)
        all_rmscv.extend(rmscv)

        split_reports[split] = {
            "manifest_rows": len(rows),
            "signals": len(signal_files),
            "labels": len(label_files),
            "audited_rows": len(rows_to_audit),
            "label_reconstruction_errors": label_errors,
            "max_label_delta": split_max_label_delta,
            "interior_mismatches": interior_mismatches,
            "max_interior_abs_delta": split_max_interior_delta,
            "source_interior_check": (
                "checked" if source_interiors_preserved
                else "skipped_post_concat_bandpass"
            ),
            "join_jump": _percentiles(jumps),
            "edge_body_rms": _percentiles(edge_body),
            "block_rms_cv": _percentiles(rmscv),
            "block_rms_cv_median": float(np.median(rmscv)) if rmscv else None,
        }

    reuse_values = list(source_reuse.values())
    reuse_report = {
        "unique_sources": len(reuse_values),
        "max": int(max(reuse_values)) if reuse_values else 0,
        **_percentiles([float(v) for v in reuse_values], (50, 95, 99)),
    }
    aggregate = {
        "join_jump": _percentiles(all_jumps),
        "edge_body_rms": _percentiles(all_edge_body),
        "block_rms_cv": _percentiles(all_rmscv),
        "block_rms_cv_median": float(np.median(all_rmscv)) if all_rmscv else None,
        "label_reconstruction_errors": total_label_errors,
        "interior_mismatches": total_interior_mismatches,
        "max_label_delta": max_label_delta,
        "max_interior_abs_delta": max_interior_delta,
    }

    if total_label_errors:
        issues.append(_issue("error", "label_reconstruction_errors", f"{total_label_errors} long samples failed label reconstruction"))
    if total_interior_mismatches:
        issues.append(_issue("error", "interior_mismatches", f"{total_interior_mismatches} source interiors differ outside noise padding"))
    if (aggregate["join_jump"]["p95"] or 0.0) > max_join_jump_p95:
        issues.append(_issue("warn", "join_jump_high", f"join jump p95 {aggregate['join_jump']['p95']:.3f} > {max_join_jump_p95:.3f}"))
    if (aggregate["edge_body_rms"]["p95"] or 0.0) > max_edge_body_rms_p95:
        issues.append(_issue("warn", "edge_body_rms_high", f"edge/body RMS p95 {aggregate['edge_body_rms']['p95']:.3f} > {max_edge_body_rms_p95:.3f}"))
    if (aggregate["block_rms_cv_median"] or 0.0) > max_block_rms_cv_median:
        issues.append(_issue("warn", "block_rms_cv_high", f"block-RMS CV median {aggregate['block_rms_cv_median']:.3f} > {max_block_rms_cv_median:.3f}"))

    severities = {i["severity"] for i in issues}
    status = "fail" if "error" in severities or (strict and issues) else "warn" if issues else "pass"
    return {
        "dataset": str(root),
        "strict": strict,
        "status": status,
        "metadata": {
            "source_dataset": str(source_root),
            "segment_len": segment_len,
            "nseq": nseq,
            "long_len": long_len,
            "noise_pad": noise_pad,
            "join_window": window,
            "rms_blocks": rms_blocks,
            "post_concat_bandpass": post_concat_bandpass,
            "source_interior_check": (
                "checked" if source_interiors_preserved
                else "skipped_post_concat_bandpass"
            ),
        },
        "manifest_rows": len(manifest_rows),
        "splits": split_reports,
        "aggregate": aggregate,
        "source_reuse": reuse_report,
        "thresholds": {
            "max_join_jump_p95": max_join_jump_p95,
            "max_edge_body_rms_p95": max_edge_body_rms_p95,
            "max_block_rms_cv_median": max_block_rms_cv_median,
        },
        "issues": issues,
    }


def _fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value:.3f}"


def _print_summary(report: dict[str, Any]) -> None:
    print(f"dataset: {report['dataset']}")
    print(f"status: {report['status']} strict={report['strict']}")
    meta = report["metadata"]
    print(
        f"metadata: source={meta['source_dataset']} segment_len={meta['segment_len']} "
        f"nseq={meta['nseq']} noise_pad={meta['noise_pad']} join_window={meta['join_window']}"
    )
    post_band = meta.get("post_concat_bandpass")
    if isinstance(post_band, dict) and post_band.get("enabled"):
        print(
            "preprocessing: post_concat_bandpass="
            f"{post_band.get('low_hz')}-{post_band.get('high_hz')} Hz "
            f"order={post_band.get('order')} "
            f"source_interior_check={meta.get('source_interior_check')}"
        )
    for split, split_report in report["splits"].items():
        print(
            f"{split}: manifest={split_report['manifest_rows']} "
            f"signals={split_report['signals']} audited={split_report['audited_rows']} "
            f"label_errors={split_report['label_reconstruction_errors']} "
            f"interior_mismatches={split_report['interior_mismatches']} "
            f"jump_p50={_fmt(split_report['join_jump']['p50'])} "
            f"jump_p95={_fmt(split_report['join_jump']['p95'])} "
            f"edge_body_p95={_fmt(split_report['edge_body_rms']['p95'])} "
            f"rmscv_p50={_fmt(split_report['block_rms_cv']['p50'])}"
        )
    agg = report["aggregate"]
    print(
        "aggregate: "
        f"jump_p50={_fmt(agg['join_jump']['p50'])} "
        f"jump_p95={_fmt(agg['join_jump']['p95'])} "
        f"jump_p99={_fmt(agg['join_jump']['p99'])} "
        f"edge_body_p95={_fmt(agg['edge_body_rms']['p95'])} "
        f"rmscv_p50={_fmt(agg['block_rms_cv']['p50'])}"
    )
    reuse = report["source_reuse"]
    print(
        f"source_reuse: unique={reuse['unique_sources']} max={reuse['max']} "
        f"p50={_fmt(reuse['p50'])} p95={_fmt(reuse['p95'])}"
    )
    for issue in report.get("issues", []):
        print(f"{issue['severity'].upper()} {issue['code']}: {issue['message']}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Non-destructive long-sequence dataset audit.")
    p.add_argument("--data-dir", required=True, help="Long-sequence YOLO dataset root.")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--max-samples-per-split", type=int, default=None)
    p.add_argument("--join-window", type=int, default=None)
    p.add_argument("--rms-blocks", type=int, default=16)
    p.add_argument("--max-join-jump-p95", type=float, default=20.0)
    p.add_argument("--max-edge-body-rms-p95", type=float, default=3.0)
    p.add_argument("--max-block-rms-cv-median", type=float, default=2.5)
    p.add_argument("--json-out", type=str, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = audit_long_sequence(
        args.data_dir,
        strict=args.strict,
        max_samples_per_split=args.max_samples_per_split,
        join_window=args.join_window,
        rms_blocks=args.rms_blocks,
        max_join_jump_p95=args.max_join_jump_p95,
        max_edge_body_rms_p95=args.max_edge_body_rms_p95,
        max_block_rms_cv_median=args.max_block_rms_cv_median,
    )
    _print_summary(report)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    return 0 if report["status"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
