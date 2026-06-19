"""Data helpers for P1.

Dataset classes are imported lazily so signal-processing helper modules can be
used without importing Torch-backed dataset code at package import time.
"""

__all__ = [
    "YoloSignalDataset",
    "yolo_collate",
    "SegmentationDataset",
    "AdaptiveBandpassDecimate",
]


def __getattr__(name):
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
