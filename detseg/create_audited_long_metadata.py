"""Create a lightweight audited metadata view for a long-sequence dataset.

The output keeps the original signals and labels by symlink, copies the
manifest, and writes a dataset.yaml with measured long-audit metadata. This is
intended for reports and strict preflight gates without mutating the validated
source dataset in place.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import yaml


SPLITS = ("train", "val", "test")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return data


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def _split_counts(source_root: Path, split: str) -> dict[str, int]:
    signals = list((source_root / split / "signals").glob("*.npy"))
    return {"total": len(signals)}


def create_audited_long_metadata(
    source_dir: str | Path,
    output_dir: str | Path,
    audit_json: str | Path,
) -> Path:
    source_root = Path(source_dir).resolve()
    output_root = Path(output_dir).resolve()
    audit_path = Path(audit_json).resolve()

    if not (source_root / "dataset.yaml").is_file():
        raise FileNotFoundError(source_root / "dataset.yaml")
    if not (source_root / "manifest.csv").is_file():
        raise FileNotFoundError(source_root / "manifest.csv")
    if output_root.exists():
        raise FileExistsError(
            f"{output_root} already exists; remove it explicitly before recreating"
        )

    audit = _load_json(audit_path)
    if audit.get("status") != "pass":
        raise ValueError(f"{audit_path} does not contain a passing long audit")

    meta = _load_yaml(source_root / "dataset.yaml")
    meta["path"] = str(output_root)
    meta["train"] = "train/signals"
    meta["val"] = "val/signals"
    meta["test"] = "test/signals"
    meta["metadata_view"] = {
        "kind": "symlinked_audited_long_sequence",
        "source_dataset_root": str(source_root),
        "audit_json": str(audit_path),
        "mutation_policy": "source dataset unchanged; signals and labels are symlinked",
    }

    splits = meta.setdefault("splits", {})
    for split in SPLITS:
        split_meta = splits.setdefault(split, {})
        if not isinstance(split_meta, dict):
            split_meta = {}
            splits[split] = split_meta
        split_meta["counts"] = _split_counts(source_root, split)

    meta["audit_results"] = {
        "long_sequence": {
            "status": audit["status"],
            "metadata": audit.get("metadata", {}),
            "aggregate": audit.get("aggregate", {}),
            "thresholds": audit.get("thresholds", {}),
            "source_reuse": audit.get("source_reuse", {}),
            "manifest_rows": audit.get("manifest_rows"),
        }
    }

    output_root.mkdir(parents=True)
    shutil.copy2(source_root / "manifest.csv", output_root / "manifest.csv")
    for split in SPLITS:
        (output_root / split).symlink_to(source_root / split, target_is_directory=True)

    with (output_root / "dataset.yaml").open("w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    return output_root


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Create a symlinked audited metadata view of a long dataset."
    )
    p.add_argument("--source-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--audit-json", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out = create_audited_long_metadata(
        args.source_dir,
        args.output_dir,
        args.audit_json,
    )
    print(f"created audited metadata view: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
