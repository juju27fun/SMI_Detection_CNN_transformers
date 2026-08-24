"""Guard geometry and source-disjoint development splits for Z8 Wave8-like data."""

from __future__ import annotations

import csv
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import yaml
from torch.utils.data import Subset

from detseg.metrics import compute_map1d, compute_prf_at_threshold


Prediction = tuple[int, float, float, float]


@dataclass(frozen=True)
class JoinGuardGeometry:
    input_length: int
    source_segment_length: int
    guard_samples_per_side: int

    @property
    def boundaries(self) -> tuple[int, ...]:
        return tuple(
            range(
                self.source_segment_length,
                self.input_length,
                self.source_segment_length,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "boundaries": list(self.boundaries)}

    def contains_center(self, center: float) -> bool:
        return any(
            boundary - self.guard_samples_per_side
            <= center
            <= boundary + self.guard_samples_per_side
            for boundary in self.boundaries
        )

    def boundary_index(self, center: float) -> int | None:
        for index, boundary in enumerate(self.boundaries, start=1):
            if (
                boundary - self.guard_samples_per_side
                <= center
                <= boundary + self.guard_samples_per_side
            ):
                return index
        return None

    def objectness_valid_mask(
        self,
        *,
        num_cells: int,
        stride: int,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Return cells that do not intersect any uncertain join guard."""
        if num_cells * stride != self.input_length:
            raise ValueError(
                f"prediction grid {num_cells}x{stride} does not cover "
                f"input_length={self.input_length}"
            )
        valid = torch.ones(num_cells, dtype=torch.bool, device=device)
        for cell in range(num_cells):
            left = cell * stride
            right = (cell + 1) * stride
            if any(
                left < boundary + self.guard_samples_per_side
                and right > boundary - self.guard_samples_per_side
                for boundary in self.boundaries
            ):
                valid[cell] = False
        return valid


def load_join_guard_geometry(dataset_root: str | Path) -> JoinGuardGeometry | None:
    root = Path(dataset_root)
    yaml_path = root / "dataset.yaml"
    if not yaml_path.is_file():
        return None
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    lengths = meta.get("signal_lengths")
    join = meta.get("join")
    if not isinstance(lengths, dict) or not isinstance(join, dict):
        return None
    input_length = lengths.get("long_sequence")
    source_length = lengths.get("source_segment")
    guard = join.get("guard_samples_per_side")
    if not all(isinstance(value, int) and value > 0 for value in (input_length, source_length, guard)):
        return None
    if input_length % source_length:
        raise ValueError("long_sequence must be divisible by source_segment")
    return JoinGuardGeometry(
        input_length=int(input_length),
        source_segment_length=int(source_length),
        guard_samples_per_side=int(guard),
    )


def manifest_parity_validation_split(
    dataset: Any,
    manifest_path: str | Path,
) -> tuple[Subset, Subset, dict[str, Any]]:
    """Split validation by source-disjoint base-group parity.

    Even group IDs are used for model selection/calibration; odd group IDs are
    untouched until the final development report. Stratum is part of the group
    identity because positive and background group counters are independent.
    """
    with Path(manifest_path).open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("split") == "val"]
    by_id = {row["long_id"]: row for row in rows}
    stems = [path.stem for path in dataset.signal_files]
    if len(by_id) != len(rows) or set(stems) != set(by_id):
        raise ValueError("validation dataset and manifest long IDs differ")

    selection: list[int] = []
    report: list[int] = []
    selection_sources: set[str] = set()
    report_sources: set[str] = set()
    group_counts = {
        "selection": {"positive": set(), "background": set()},
        "report": {"positive": set(), "background": set()},
    }
    for index, stem in enumerate(stems):
        row = by_id[stem]
        stratum = row["stratum"]
        group_id = int(row["group_id"])
        target = "selection" if group_id % 2 == 0 else "report"
        (selection if target == "selection" else report).append(index)
        group_counts[target][stratum].add(group_id)
        sources = {value for value in row.get("source_ids", "").split(";") if value}
        (selection_sources if target == "selection" else report_sources).update(sources)

    overlap = selection_sources & report_sources
    if overlap:
        raise ValueError(
            f"manifest parity split is not source-disjoint: {sorted(overlap)[:5]}"
        )
    if not selection or not report:
        raise ValueError("manifest parity split produced an empty partition")
    summary = {
        "policy": "manifest_group_parity",
        "selection_rule": "even group_id within each stratum",
        "report_rule": "odd group_id within each stratum",
        "selection_samples": len(selection),
        "report_samples": len(report),
        "selection_unique_sources": len(selection_sources),
        "report_unique_sources": len(report_sources),
        "cross_partition_source_ids": len(overlap),
        "groups": {
            partition: {
                stratum: len(values)
                for stratum, values in strata.items()
            }
            for partition, strata in group_counts.items()
        },
    }
    return Subset(dataset, selection), Subset(dataset, report), summary


def filter_non_guard_predictions(
    predictions: Sequence[Sequence[Prediction]],
    geometry: JoinGuardGeometry,
) -> list[list[Prediction]]:
    return [
        [
            prediction
            for prediction in rows
            if not geometry.contains_center((prediction[2] + prediction[3]) / 2.0)
        ]
        for rows in predictions
    ]


def guard_aware_development_metrics(
    predictions: Sequence[Sequence[Prediction]],
    ground_truths: Sequence[Sequence[tuple[int, float, float]]],
    *,
    geometry: JoinGuardGeometry,
    num_classes: int,
    operating_threshold: float,
) -> dict[str, Any]:
    """Report operational and synthetic-guard-separated detection metrics."""
    non_guard = filter_non_guard_predictions(predictions, geometry)
    raw_map = compute_map1d(predictions, ground_truths, num_classes=num_classes)
    non_guard_map = compute_map1d(non_guard, ground_truths, num_classes=num_classes)
    raw_prf = compute_prf_at_threshold(
        predictions,
        ground_truths,
        num_classes=num_classes,
        score_thresh=operating_threshold,
        iou_thresh=0.5,
    )
    non_guard_prf = compute_prf_at_threshold(
        non_guard,
        ground_truths,
        num_classes=num_classes,
        score_thresh=operating_threshold,
        iou_thresh=0.5,
    )

    boundary_counts = {str(index): 0 for index in range(1, len(geometry.boundaries) + 1)}
    guard_scores: list[float] = []
    for rows in predictions:
        for _, score, left, right in rows:
            if score < operating_threshold:
                continue
            boundary = geometry.boundary_index((left + right) / 2.0)
            if boundary is not None:
                boundary_counts[str(boundary)] += 1
                guard_scores.append(float(score))
    raw_fp = sum(int(row["fp"]) for row in raw_prf["per_class"])
    guard_count = len(guard_scores)
    n_sequences = len(predictions)
    n_join_opportunities = n_sequences * len(geometry.boundaries)
    guard_fraction_fp = guard_count / raw_fp if raw_fp else 0.0
    map_gap = raw_map["mAP@0.5"] - non_guard_map["mAP@0.5"]
    alarm_reasons = []
    if n_join_opportunities and guard_count / n_join_opportunities > 0.10:
        alarm_reasons.append("guard_predictions_per_join_gt_0.10")
    if guard_fraction_fp > 0.25:
        alarm_reasons.append("guard_fraction_of_false_positives_gt_0.25")
    if abs(map_gap) > 0.03:
        alarm_reasons.append("raw_non_guard_map_gap_gt_0.03")

    sorted_scores = sorted(guard_scores)
    return {
        "operating_threshold": float(operating_threshold),
        "raw": {"map": raw_map, "prf_at_threshold": raw_prf},
        "non_guard": {"map": non_guard_map, "prf_at_threshold": non_guard_prf},
        "guard": {
            "prediction_count": guard_count,
            "predictions_per_join": (
                guard_count / n_join_opportunities if n_join_opportunities else 0.0
            ),
            "fraction_of_raw_false_positives": guard_fraction_fp,
            "boundary_counts": boundary_counts,
            "score_median": statistics.median(sorted_scores) if sorted_scores else None,
            "score_max": max(sorted_scores) if sorted_scores else None,
        },
        "raw_minus_non_guard_mAP@0.5": map_gap,
        "shortcut_alarm": {
            "triggered": bool(alarm_reasons),
            "reasons": alarm_reasons,
            "thresholds": {
                "max_predictions_per_join": 0.10,
                "max_fraction_of_false_positives": 0.25,
                "max_abs_mAP@0.5_gap": 0.03,
            },
        },
    }


def subset_sample_ids(subset: Subset) -> list[str]:
    dataset = subset.dataset
    return [dataset.signal_files[index].stem for index in subset.indices]
