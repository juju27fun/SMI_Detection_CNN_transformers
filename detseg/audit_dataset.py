"""Non-destructive integrity audit for YOLO-style 1D datasets.

The audit intentionally separates provenance categories:

- ``generation_params`` are ``generated`` only when they are present in
  ``dataset.yaml`` from generation time.
- ``audit_results`` are ``measured`` only when measured audit results are
  present in ``dataset.yaml``.
- split counts are always re-measured from files and compared with the YAML
  declaration; stale YAML counts are reported, not repaired.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


SPLITS = ("train", "val", "test")
LABEL_EPS = 1e-6
DEFAULT_WIDE_LABEL_THRESHOLD = 0.5
DEFAULT_NEAR_EDGE_THRESHOLD = 0.01
DEFAULT_MIN_TRACKING_PASS_FRAC = 0.95


def _issue(severity: str, code: str, message: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "message": message}


def _extract_declared_counts(value: Any) -> dict[str, int] | None:
    if isinstance(value, int):
        return {"total": value}
    if not isinstance(value, dict):
        return None

    for key in ("counts", "class_counts", "actual_counts"):
        counts = value.get(key)
        if isinstance(counts, dict):
            out = {str(k): int(v) for k, v in counts.items() if isinstance(v, int)}
            if len(out) == len(counts):
                return out

    out = {str(k): int(v) for k, v in value.items() if isinstance(v, int)}
    if len(out) == len(value):
        return out
    for key in ("total", "count", "n", "num_samples", "samples", "files"):
        count = value.get(key)
        if isinstance(count, int):
            return {"total": int(count)}
    return None


def _split_yaml_counts(meta: dict[str, Any], split: str) -> dict[str, int] | None:
    splits = meta.get("splits")
    if not isinstance(splits, dict):
        return None
    return _extract_declared_counts(splits.get(split))


def _empty_label_quality(class_names: list[str]) -> dict[str, Any]:
    return {
        "total": 0,
        "invalid": 0,
        "wide": 0,
        "near_edge": 0,
        "by_class": {
            **{
                name: {"total": 0, "invalid": 0, "wide": 0, "near_edge": 0}
                for name in class_names
            },
            "unknown": {"total": 0, "invalid": 0, "wide": 0, "near_edge": 0},
        },
    }


def _add_label_quality(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key in ("total", "invalid", "wide", "near_edge"):
        dst[key] += src[key]
    for cls, values in src["by_class"].items():
        if cls not in dst["by_class"]:
            dst["by_class"][cls] = {
                "total": 0,
                "invalid": 0,
                "wide": 0,
                "near_edge": 0,
            }
        for key in ("total", "invalid", "wide", "near_edge"):
            dst["by_class"][cls][key] += values[key]


def _class_from_id(cid: int, class_names: list[str]) -> str:
    if 0 <= cid < len(class_names):
        return class_names[cid]
    return "unknown"


def _read_label_rows(
    path: Path,
    class_names: list[str],
    *,
    wide_label_threshold: float,
    near_edge_threshold: float,
) -> dict[str, Any]:
    """Return label-quality counters for one label file."""
    quality = _empty_label_quality(class_names)
    if not path.is_file() or path.stat().st_size == 0:
        return quality

    with path.open("r") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            cls = "unknown"
            invalid = False
            try:
                cid = int(parts[0])
                center = float(parts[1])
                width = float(parts[2])
                cls = _class_from_id(cid, class_names)
            except (IndexError, ValueError):
                center = width = 0.0
                invalid = True
            quality["total"] += 1
            quality["by_class"][cls]["total"] += 1

            if len(parts) != 3:
                invalid = True
            if invalid:
                quality["invalid"] += 1
                quality["by_class"][cls]["invalid"] += 1
                continue

            left = center - width / 2.0
            right = center + width / 2.0
            if not (
                -LABEL_EPS <= center <= 1.0 + LABEL_EPS
                and -LABEL_EPS <= width <= 1.0 + LABEL_EPS
                and -LABEL_EPS <= left <= right <= 1.0 + LABEL_EPS
            ):
                quality["invalid"] += 1
                quality["by_class"][cls]["invalid"] += 1
            if width >= wide_label_threshold:
                quality["wide"] += 1
                quality["by_class"][cls]["wide"] += 1
            if left <= near_edge_threshold or right >= 1.0 - near_edge_threshold:
                quality["near_edge"] += 1
                quality["by_class"][cls]["near_edge"] += 1
    return quality


def _class_from_stem(stem: str, class_names: list[str]) -> str | None:
    for name in class_names:
        if stem == name or stem.startswith(f"{name}_"):
            return name
    return None


def _measure_split(
    root: Path,
    split: str,
    class_names: list[str],
    *,
    wide_label_threshold: float,
    near_edge_threshold: float,
    max_near_edge_frac: float,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    split_root = root / split
    signals_dir = split_root / "signals"
    labels_dir = split_root / "labels"
    issues: list[dict[str, str]] = []

    if not signals_dir.is_dir():
        issues.append(_issue("error", "missing_signals_dir", f"{split}: missing {signals_dir}"))
        return {"signals": 0, "labels": 0, "total": 0, "class_counts": {}}, issues
    if not labels_dir.is_dir():
        issues.append(_issue("error", "missing_labels_dir", f"{split}: missing {labels_dir}"))
        return {"signals": 0, "labels": 0, "total": 0, "class_counts": {}}, issues

    signals = sorted(signals_dir.glob("*.npy"))
    labels = sorted(labels_dir.glob("*.txt"))
    signal_stems = {p.stem for p in signals}
    label_stems = {p.stem for p in labels}

    missing_labels = sorted(signal_stems - label_stems)
    orphan_labels = sorted(label_stems - signal_stems)
    if missing_labels:
        issues.append(_issue("error", "missing_labels", f"{split}: {len(missing_labels)} signals lack labels"))
    if orphan_labels:
        issues.append(_issue("error", "orphan_labels", f"{split}: {len(orphan_labels)} labels lack signals"))

    class_counts = {name: 0 for name in class_names}
    background = 0
    label_quality = _empty_label_quality(class_names)
    for sig in signals:
        label_path = labels_dir / f"{sig.stem}.txt"
        sample_quality = _read_label_rows(
            label_path,
            class_names,
            wide_label_threshold=wide_label_threshold,
            near_edge_threshold=near_edge_threshold,
        )
        _add_label_quality(label_quality, sample_quality)
        cls = _class_from_stem(sig.stem, class_names)
        if cls is None or sample_quality["total"] == 0:
            background += 1
        else:
            class_counts[cls] += 1

    event_rows = label_quality["total"]
    invalid_rows = label_quality["invalid"]
    wide_rows = label_quality["wide"]
    near_edge_rows = label_quality["near_edge"]
    if invalid_rows:
        issues.append(_issue("error", "invalid_label_rows", f"{split}: {invalid_rows} invalid label rows"))
    if wide_rows:
        issues.append(
            _issue(
                "warn",
                "wide_labels",
                f"{split}: {wide_rows} labels have width >= {wide_label_threshold}",
            )
        )
    near_edge_frac = near_edge_rows / event_rows if event_rows else 0.0
    if near_edge_frac > max_near_edge_frac:
        issues.append(
            _issue(
                "warn",
                "near_edge_label_gate",
                f"{split}: near-edge label fraction {near_edge_frac:.4f} "
                f"> {max_near_edge_frac:.4f}",
            )
        )

    measured = {
        "signals": len(signals),
        "labels": len(labels),
        "total": len(signals),
        "class_counts": {**class_counts, "background": background},
        "event_rows": event_rows,
        "invalid_label_rows": invalid_rows,
        "wide_labels": wide_rows,
        "near_edge_labels": near_edge_rows,
        "label_quality_by_class": label_quality["by_class"],
        "missing_label_files": len(missing_labels),
        "orphan_label_files": len(orphan_labels),
    }
    return measured, issues


def _audit_tracking_results(
    meta: dict[str, Any],
    class_names: list[str],
    *,
    min_tracking_pass_frac: float,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    audit_results = meta.get("audit_results")
    if not isinstance(audit_results, dict):
        return {}, []
    long_sequence = audit_results.get("long_sequence")
    if isinstance(long_sequence, dict):
        return {"long_sequence": long_sequence}, []

    report: dict[str, Any] = {}
    issues: list[dict[str, str]] = []
    for name in class_names:
        cls_audit = audit_results.get(name)
        if not isinstance(cls_audit, dict):
            issues.append(_issue("warn", "missing_class_audit", f"audit_results lacks {name}"))
            continue
        tracking = cls_audit.get("tracking_ratio")
        durations = cls_audit.get("duration_samples")
        events = cls_audit.get("events")
        cls_report = {
            "events": events,
            "tracking_ratio": tracking if isinstance(tracking, dict) else None,
            "duration_samples": durations if isinstance(durations, dict) else None,
        }
        report[name] = cls_report

        if not isinstance(events, int) or events <= 0:
            issues.append(_issue("warn", "bad_audit_event_count", f"{name}: bad or missing event count"))
        if not isinstance(tracking, dict):
            issues.append(_issue("warn", "missing_tracking_ratio", f"{name}: missing tracking_ratio"))
        else:
            for key in ("p50", "fraction_pass_1.5"):
                if key not in tracking:
                    issues.append(_issue("warn", "missing_tracking_metric", f"{name}: missing tracking_ratio.{key}"))
            pass_frac = tracking.get("fraction_pass_1.5")
            if isinstance(pass_frac, (int, float)) and pass_frac < min_tracking_pass_frac:
                issues.append(
                    _issue(
                        "warn",
                        "tracking_pass_fraction_low",
                        f"{name}: fraction_pass_1.5 {pass_frac:.4f} "
                        f"< {min_tracking_pass_frac:.4f}",
                    )
                )
        if not isinstance(durations, dict):
            issues.append(_issue("warn", "missing_duration_samples", f"{name}: missing duration_samples"))
        else:
            for key in ("p25", "p50", "p75", "min", "max"):
                if key not in durations:
                    issues.append(_issue("warn", "missing_duration_metric", f"{name}: missing duration_samples.{key}"))

    rejection_log = audit_results.get("rejection_log")
    if isinstance(rejection_log, dict):
        report["rejection_log"] = rejection_log
    return report, issues


def audit_dataset(
    data_dir: str | Path,
    *,
    strict: bool = False,
    wide_label_threshold: float = DEFAULT_WIDE_LABEL_THRESHOLD,
    near_edge_threshold: float = DEFAULT_NEAR_EDGE_THRESHOLD,
    max_near_edge_frac: float = 1.0,
    min_tracking_pass_frac: float = DEFAULT_MIN_TRACKING_PASS_FRAC,
) -> dict[str, Any]:
    root = Path(data_dir)
    yaml_path = root / "dataset.yaml"
    issues: list[dict[str, str]] = []

    if not yaml_path.is_file():
        return {
            "dataset": str(root),
            "strict": strict,
            "status": "fail",
            "issues": [_issue("error", "missing_dataset_yaml", f"missing {yaml_path}")],
        }

    with yaml_path.open("r") as f:
        meta = yaml.safe_load(f) or {}
    if not isinstance(meta, dict):
        return {
            "dataset": str(root),
            "strict": strict,
            "status": "fail",
            "issues": [_issue("error", "bad_dataset_yaml", f"{yaml_path} is not a mapping")],
        }

    class_names = [str(x) for x in meta.get("names", [])]
    provenance = {
        "generation_params": "generated" if "generation_params" in meta else "missing",
        "audit_results": "measured" if "audit_results" in meta else "missing",
        "counts": "declared_yaml_compared_to_measured_files",
    }
    if provenance["generation_params"] == "missing":
        issues.append(_issue("warn", "missing_generation_params", "dataset.yaml lacks generation_params"))
    if provenance["audit_results"] == "missing":
        issues.append(_issue("warn", "missing_audit_results", "dataset.yaml lacks audit_results"))

    split_reports: dict[str, Any] = {}
    for split in SPLITS:
        measured, split_issues = _measure_split(
            root,
            split,
            class_names,
            wide_label_threshold=wide_label_threshold,
            near_edge_threshold=near_edge_threshold,
            max_near_edge_frac=max_near_edge_frac,
        )
        issues.extend(split_issues)
        declared = _split_yaml_counts(meta, split)
        split_report = {
            "counts_yaml": declared,
            "counts_measured": measured,
            "counts_match": None,
        }
        if declared is None:
            issues.append(_issue("warn", "missing_split_counts", f"{split}: no parseable YAML counts"))
        else:
            yaml_total = int(declared.get("total", sum(declared.values())))
            split_report["counts_match"] = yaml_total == measured["total"]
            if yaml_total != measured["total"]:
                issues.append(
                    _issue(
                        "warn",
                        "stale_split_count",
                        f"{split}: YAML total {yaml_total} != measured signals {measured['total']}",
                    )
                )
        split_reports[split] = split_report

    audit_quality, audit_issues = _audit_tracking_results(
        meta,
        class_names,
        min_tracking_pass_frac=min_tracking_pass_frac,
    )
    issues.extend(audit_issues)

    severities = {i["severity"] for i in issues}
    status = "fail" if "error" in severities or (strict and issues) else "warn" if issues else "pass"
    return {
        "dataset": str(root),
        "dataset_yaml": str(yaml_path),
        "strict": strict,
        "status": status,
        "provenance": provenance,
        "thresholds": {
            "wide_label_threshold": wide_label_threshold,
            "near_edge_threshold": near_edge_threshold,
            "max_near_edge_frac": max_near_edge_frac,
            "min_tracking_pass_frac": min_tracking_pass_frac,
        },
        "splits": split_reports,
        "audit_quality": audit_quality,
        "issues": issues,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(f"dataset: {report['dataset']}")
    print(f"status: {report['status']} strict={report['strict']}")
    provenance = report.get("provenance", {})
    if provenance:
        print(
            "provenance: "
            f"generation_params={provenance.get('generation_params')} "
            f"audit_results={provenance.get('audit_results')} "
            f"counts={provenance.get('counts')}"
        )
    for split, split_report in report.get("splits", {}).items():
        measured = split_report["counts_measured"]
        declared = split_report["counts_yaml"]
        declared_total = None if declared is None else int(declared.get("total", sum(declared.values())))
        print(
            f"{split}: measured={measured['total']} yaml={declared_total} "
            f"match={split_report['counts_match']} "
            f"invalid_rows={measured['invalid_label_rows']} "
            f"wide={measured['wide_labels']} "
            f"near_edge={measured['near_edge_labels']}"
        )
        for cls, q in measured.get("label_quality_by_class", {}).items():
            if q["total"] or q["wide"] or q["near_edge"] or q["invalid"]:
                print(
                    f"  {cls}: labels={q['total']} invalid={q['invalid']} "
                    f"wide={q['wide']} near_edge={q['near_edge']}"
                )
    audit_quality = report.get("audit_quality", {})
    for cls, values in audit_quality.items():
        if cls == "rejection_log":
            continue
        tracking = values.get("tracking_ratio") or {}
        durations = values.get("duration_samples") or {}
        print(
            f"audit_results {cls}: events={values.get('events')} "
            f"tracking_p50={tracking.get('p50')} "
            f"pass_1.5={tracking.get('fraction_pass_1.5')} "
            f"duration_p50={durations.get('p50')}"
        )
    rejection = audit_quality.get("rejection_log")
    if isinstance(rejection, dict):
        print(f"audit_results rejection_log.total={rejection.get('total')}")
    for issue in report.get("issues", []):
        print(f"{issue['severity'].upper()} {issue['code']}: {issue['message']}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Non-destructive YOLO dataset metadata/integrity audit.")
    p.add_argument("--data-dir", required=True, help="YOLO dataset root containing dataset.yaml.")
    p.add_argument("--strict", action="store_true", help="Return non-zero for warnings as well as errors.")
    p.add_argument("--wide-label-threshold", type=float, default=DEFAULT_WIDE_LABEL_THRESHOLD)
    p.add_argument("--near-edge-threshold", type=float, default=DEFAULT_NEAR_EDGE_THRESHOLD)
    p.add_argument("--max-near-edge-frac", type=float, default=1.0)
    p.add_argument("--min-tracking-pass-frac", type=float, default=DEFAULT_MIN_TRACKING_PASS_FRAC)
    p.add_argument("--json-out", type=str, default=None, help="Optional path to write the full audit JSON.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = audit_dataset(
        args.data_dir,
        strict=args.strict,
        wide_label_threshold=args.wide_label_threshold,
        near_edge_threshold=args.near_edge_threshold,
        max_near_edge_frac=args.max_near_edge_frac,
        min_tracking_pass_frac=args.min_tracking_pass_frac,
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
