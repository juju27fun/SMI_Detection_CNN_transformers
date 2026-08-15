"""Data helpers for P1.

Dataset classes are imported lazily so signal-processing helper modules can be
used without importing Torch-backed dataset code at package import time.
"""

__all__ = [
    "YoloSignalDataset",
    "yolo_collate",
    "ConfidenceDetectionDataset",
    "ConfidenceTarget",
    "SyntheticSubsetDataset",
    "LedgerWave8ReplayDataset",
    "LedgerWave8ReservedNoiseDataset",
    "ConfidenceControlDataset",
    "confidence_collate",
    "control_collate",
    "SegmentationDataset",
    "AdaptiveBandpassDecimate",
]


def __getattr__(name):
    if name in {
        "ConfidenceDetectionDataset", "ConfidenceTarget",
        "SyntheticSubsetDataset", "LedgerWave8ReplayDataset",
        "LedgerWave8ReservedNoiseDataset", "ConfidenceControlDataset",
        "confidence_collate", "control_collate",
    }:
        from detseg.data.confidence_detection import (
            ConfidenceDetectionDataset,
            ConfidenceControlDataset,
            ConfidenceTarget,
            LedgerWave8ReplayDataset,
            LedgerWave8ReservedNoiseDataset,
            SyntheticSubsetDataset,
            confidence_collate,
            control_collate,
        )

        return {
            "ConfidenceDetectionDataset": ConfidenceDetectionDataset,
            "ConfidenceControlDataset": ConfidenceControlDataset,
            "ConfidenceTarget": ConfidenceTarget,
            "SyntheticSubsetDataset": SyntheticSubsetDataset,
            "LedgerWave8ReplayDataset": LedgerWave8ReplayDataset,
            "LedgerWave8ReservedNoiseDataset": LedgerWave8ReservedNoiseDataset,
            "confidence_collate": confidence_collate,
            "control_collate": control_collate,
        }[name]
    if name in {"YoloSignalDataset", "yolo_collate"}:
        from detseg.data.yolo_dataset import YoloSignalDataset, yolo_collate

        return {
            "YoloSignalDataset": YoloSignalDataset,
            "yolo_collate": yolo_collate,
        }[name]
    if name == "SegmentationDataset":
        from detseg.data.seg_dataset import SegmentationDataset

        return SegmentationDataset
    if name == "AdaptiveBandpassDecimate":
        from detseg.data.transforms import AdaptiveBandpassDecimate

        return AdaptiveBandpassDecimate
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
