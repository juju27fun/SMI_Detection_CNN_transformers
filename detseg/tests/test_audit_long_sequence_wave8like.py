from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from detseg.audit_long_sequence import audit_long_sequence


def test_audit_accepts_wave8like_manifest_aliases_and_class_projection(tmp_path: Path) -> None:
    source = tmp_path / "source"
    derived = tmp_path / "derived"
    manifest_rows = []
    for split in ("train", "val", "test"):
        source_signal_dir = source / split / "signals"
        source_label_dir = source / split / "labels"
        long_signal_dir = derived / split / "signals"
        long_label_dir = derived / split / "labels"
        for directory in (
            source_signal_dir,
            source_label_dir,
            long_signal_dir,
            long_label_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        np.save(source_signal_dir / "unclear.npy", np.arange(16, dtype=np.float64))
        source_label_dir.joinpath("unclear.txt").write_text("3 0.5 0.25\n")
        long_id = f"long_{split}_00000"
        np.save(long_signal_dir / f"{long_id}.npy", np.arange(32, dtype=np.float64))
        long_label_dir.joinpath(f"{long_id}.txt").write_text("")
        manifest_rows.append(
            {
                "long_id": long_id,
                "split": split,
                "source_ids": "unclear;unclear",
                "permutation": "0,1",
            }
        )

    with (derived / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("long_id", "split", "source_ids", "permutation")
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    metadata = {
        "signal_lengths": {"source_segment": 16, "long_sequence": 32},
        "generation_params": {
            "source_dataset": str(source),
            "segment_len": 16,
            "nseq": 2,
            "noise_pad": 0,
            "label_class_ids": [0, 1, 2],
            "post_concat_bandpass": {"enabled": True},
        },
    }
    (derived / "dataset.yaml").write_text(json.dumps(metadata))

    report = audit_long_sequence(derived, strict=False)
    assert report["aggregate"]["label_reconstruction_errors"] == 0
    assert all(
        split_report["label_reconstruction_errors"] == 0
        for split_report in report["splits"].values()
    )

