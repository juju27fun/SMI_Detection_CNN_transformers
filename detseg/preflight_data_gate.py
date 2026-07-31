"""Pre-training dataset integrity gate.

This module wraps the non-destructive dataset audits in a small preflight
contract for training entry points. Warning mode keeps legacy workflows
readable; strict mode fails before expensive training starts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from detseg.audit_dataset import audit_dataset
from detseg.audit_long_sequence import audit_long_sequence
from detseg.audit_z8_wave8like import FORMAT as Z8_WAVE8LIKE_FORMAT
from detseg.audit_z8_wave8like import audit_z8_wave8like_reference


def _issue(severity: str, code: str, message: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "message": message}


def _load_yaml(root: Path) -> dict[str, Any]:
    yaml_path = root / "dataset.yaml"
    if not yaml_path.is_file():
        return {}
    with yaml_path.open("r") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _infer_source_segment(root: Path, native_length: int) -> int | None:
    meta = _load_yaml(root)
    lengths = meta.get("signal_lengths")
    if not isinstance(lengths, dict):
        return None
    source_segment = lengths.get("source_segment")
    if source_segment is None:
        return None
    source_segment = int(source_segment)
    if 0 < source_segment < native_length and native_length % source_segment == 0:
        return source_segment
    return None


def _summarize_issues(report: dict[str, Any], prefix: str) -> list[dict[str, str]]:
    issues = []
    for issue in report.get("issues", []):
        issues.append(
            _issue(
                issue.get("severity", "warn"),
                f"{prefix}.{issue.get('code', 'issue')}",
                issue.get("message", ""),
            )
        )
    return issues


def _summarize_long_metadata_issues(report: dict[str, Any]) -> list[dict[str, str]]:
    """Summarize only metadata issues relevant to long-sequence preflight.

    ``audit_dataset`` also knows about single-segment tracking audit fields.
    Those class-level tracking fields are not expected when the YAML contains a
    measured ``audit_results.long_sequence`` block.
    """
    audit_results = (
        report.get("reports", {})
        .get("dataset_metadata", {})
        .get("audit_quality", {})
    )
    _ = audit_results  # kept for backwards-compatible report shape handling
    issues = []
    for issue in report.get("issues", []):
        code = issue.get("code", "issue")
        if code in {
            "missing_class_audit",
            "bad_audit_event_count",
            "missing_tracking_ratio",
            "missing_tracking_metric",
            "tracking_pass_fraction_low",
            "missing_duration_samples",
            "missing_duration_metric",
        }:
            continue
        issues.append(
            _issue(
                issue.get("severity", "warn"),
                f"dataset_metadata.{code}",
                issue.get("message", ""),
            )
        )
    return issues


def run_pretraining_gate(
    data_dir: str | Path,
    *,
    mode: str = "warn",
    decim_factor: int = 1,
    native_length: int = 65536,
    decim_segment_length: int | None = None,
    max_long_samples_per_split: int | None = None,
) -> dict[str, Any]:
    """Run the applicable non-destructive pre-training checks.

    Parameters
    ----------
    mode:
        ``off`` disables the gate, ``warn`` reports issues without failing,
        and ``strict`` turns audit warnings into pre-training failures.
    """
    root = Path(data_dir)
    if mode not in {"off", "warn", "strict"}:
        raise ValueError(f"unknown pretraining gate mode: {mode}")
    if mode == "off":
        return {
            "dataset": str(root),
            "mode": mode,
            "dataset_kind": "unknown",
            "status": "skipped",
            "issues": [],
        }

    strict = mode == "strict"
    is_long = (root / "manifest.csv").is_file()
    metadata = _load_yaml(root)
    is_z8_wave8like = metadata.get("format") == Z8_WAVE8LIKE_FORMAT
    issues: list[dict[str, str]] = []
    reports: dict[str, Any] = {}
    strict_audit_failed = False

    if is_z8_wave8like:
        wave8like_report = audit_z8_wave8like_reference(
            root,
            max_samples_per_split=max_long_samples_per_split,
        )
        reports["z8_wave8like"] = wave8like_report
        issues.extend(_summarize_issues(wave8like_report, "z8_wave8like"))
        strict_audit_failed = wave8like_report["status"] == "fail"
    elif is_long:
        long_report = audit_long_sequence(
            root,
            strict=strict,
            max_samples_per_split=max_long_samples_per_split,
        )
        reports["long_sequence"] = long_report
        issues.extend(_summarize_issues(long_report, "long_sequence"))
        strict_audit_failed = strict_audit_failed or long_report["status"] == "fail"

        # Keep long metadata/provenance visible, but do not make missing
        # audit_results fatal in strict mode when the waveform audit itself is
        # clean. Structural errors still fail.
        metadata_report = audit_dataset(root, strict=False)
        reports["dataset_metadata"] = metadata_report
        issues.extend(_summarize_long_metadata_issues(metadata_report))
    else:
        dataset_report = audit_dataset(root, strict=strict)
        reports["dataset"] = dataset_report
        issues.extend(_summarize_issues(dataset_report, "dataset"))
        strict_audit_failed = strict_audit_failed or dataset_report["status"] == "fail"

    inferred_segment = None
    effective_segment = None
    if decim_factor > 1:
        inferred_segment = _infer_source_segment(root, native_length)
        effective_segment = decim_segment_length or inferred_segment
        if is_long and effective_segment is None:
            severity = "error" if strict else "warn"
            issues.append(
                _issue(
                    severity,
                    "preprocessing.global_fft_decimation",
                    "D>1 long-sequence run has no decim_segment_length and "
                    "cannot infer signal_lengths.source_segment; this implies "
                    "global FFT filtering across joins.",
                )
            )
        if effective_segment is not None:
            if native_length % effective_segment != 0:
                issues.append(
                    _issue(
                        "error",
                        "preprocessing.bad_decim_segment_length",
                        f"native_length {native_length} is not divisible by "
                        f"decim_segment_length {effective_segment}",
                    )
                )
            if effective_segment % decim_factor != 0:
                issues.append(
                    _issue(
                        "error",
                        "preprocessing.bad_decim_factor",
                        f"decim_segment_length {effective_segment} is not "
                        f"divisible by decim_factor {decim_factor}",
                    )
                )

    severities = {issue["severity"] for issue in issues}
    status = "fail" if "error" in severities or strict_audit_failed else "warn" if issues else "pass"
    return {
        "dataset": str(root),
        "mode": mode,
        "dataset_kind": (
            "z8_wave8like_reference"
            if is_z8_wave8like
            else "long_sequence"
            if is_long
            else "single_segment"
        ),
        "status": status,
        "preprocessing": {
            "decim_factor": int(decim_factor),
            "native_length": int(native_length),
            "decim_segment_length": (
                int(decim_segment_length) if decim_segment_length is not None else None
            ),
            "inferred_decim_segment_length": (
                int(inferred_segment) if inferred_segment is not None else None
            ),
            "effective_decim_segment_length": (
                int(effective_segment) if effective_segment is not None else None
            ),
        },
        "reports": reports,
        "issues": issues,
    }


def print_gate_summary(report: dict[str, Any]) -> None:
    print(
        f"data_gate: dataset={report['dataset']} kind={report['dataset_kind']} "
        f"mode={report['mode']} status={report['status']}"
    )
    prep = report.get("preprocessing") or {}
    if prep.get("decim_factor", 1) > 1:
        print(
            "data_gate preprocessing: "
            f"D={prep.get('decim_factor')} native={prep.get('native_length')} "
            f"decim_segment={prep.get('effective_decim_segment_length')}"
        )
    for issue in report.get("issues", []):
        print(f"DATA_GATE {issue['severity'].upper()} {issue['code']}: {issue['message']}")


def enforce_pretraining_gate(**kwargs: Any) -> dict[str, Any]:
    report = run_pretraining_gate(**kwargs)
    print_gate_summary(report)
    if report["status"] == "fail":
        raise SystemExit(
            f"pre-training data gate failed for {report['dataset']} "
            f"(mode={report['mode']})"
        )
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pre-training data integrity gate.")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--mode", choices=["off", "warn", "strict"], default="warn")
    p.add_argument("--decim-factor", type=int, default=1)
    p.add_argument("--native-length", type=int, default=65536)
    p.add_argument("--decim-segment-length", type=int, default=None)
    p.add_argument("--max-long-samples-per-split", type=int, default=None)
    p.add_argument("--json-out", type=str, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = run_pretraining_gate(
        args.data_dir,
        mode=args.mode,
        decim_factor=args.decim_factor,
        native_length=args.native_length,
        decim_segment_length=args.decim_segment_length,
        max_long_samples_per_split=args.max_long_samples_per_split,
    )
    print_gate_summary(report)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    return 0 if report["status"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
