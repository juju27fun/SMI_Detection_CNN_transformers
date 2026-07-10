#!/usr/bin/env python3
"""Visualize P1 detector predictions against YOLO ground truth labels.

This ports the useful prediction-vs-ground-truth view from
``particle_detector/visualize.py`` onto P1's own dataset/model/decoder stack.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import patches
from matplotlib.lines import Line2D
import numpy as np
import torch

from detseg.data import AdaptiveBandpassDecimate, YoloSignalDataset
from detseg.metrics import (
    decode_detr_predictions,
    decode_fcos_predictions,
    decode_predictions,
)
from detseg.postprocess import load_checkpoint_into, rebuild_model


DEFAULT_CLASS_NAMES = ["2um", "4um", "10um"]


class CheckpointLoadError(RuntimeError):
    """User-facing checkpoint/model incompatibility error."""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualize P1 1D detector predictions vs YOLO labels."
    )
    p.add_argument("--run-json", required=True, type=Path,
                   help="Training run JSON, e.g. detseg_output/runs/<run_tag>.json.")
    p.add_argument("--checkpoint", required=True, type=Path,
                   help="Detector checkpoint, e.g. detseg_output/<run_tag>_best.pth.")
    p.add_argument("--data-dir", default=Path("datasets/processed/yolo-v3/v1"), type=Path,
                   help="YOLO dataset root containing train/val/test splits.")
    p.add_argument("--split", default="test", choices=("train", "val", "test"),
                   help="Dataset split to visualize.")
    p.add_argument("--n-samples", default=12, type=int,
                   help="Number of samples to render.")
    p.add_argument("--start-index", default=0, type=int,
                   help="First dataset index to visualize.")
    p.add_argument("--class-filter", default="all",
                   help="Only visualize samples containing this class name/id, e.g. 10um or 2.")
    p.add_argument("--score-thresh", default=None, type=float,
                   help="Prediction score threshold. Defaults to run JSON value or 0.3.")
    p.add_argument("--nms-iou", default=None, type=float,
                   help="NMS IoU for YOLO/FCOS decoders. Defaults to run JSON value or 0.5.")
    p.add_argument("--max-per-signal", default=50, type=int,
                   help="Maximum decoded predictions per signal.")
    p.add_argument("--output-file", default=Path("visualizations/predictions.png"), type=Path,
                   help="Output image path.")
    p.add_argument("--samples-per-page", default=6, type=int,
                   help="Samples per page for PDF output. Ignored for non-PDF outputs.")
    p.add_argument("--page-title-prefix", default=None,
                   help="Optional title prefix for PDF pages, e.g. run tag or sweep name.")
    p.add_argument("--device", default=None,
                   help="Device: cpu, cuda, or omitted for cuda-if-available.")
    p.add_argument("--x-axis", default="samples", choices=("samples", "ms"),
                   help="Render x-axis in sample indices or milliseconds.")
    p.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                   help="Use the same per-signal normalization as training.")
    return p.parse_args()


def load_run_record(path: Path) -> dict:
    with path.open("r") as f:
        return json.load(f)


def load_visualization_checkpoint(
    model: torch.nn.Module,
    checkpoint: Path,
    run_json: Path,
) -> None:
    try:
        load_checkpoint_into(model, checkpoint)
    except RuntimeError as exc:
        raise CheckpointLoadError(
            "Failed to load checkpoint into the model rebuilt from the run JSON. "
            "This usually means the checkpoint was produced with an older model "
            "implementation or with training options not captured in the JSON. "
            f"run_json={run_json} checkpoint={checkpoint}"
        ) from exc


def load_dataset_metadata(data_dir: Path) -> tuple[list[str], float | None, dict]:
    """Return class names, sampling frequency, and raw dataset metadata."""
    yaml_path = data_dir / "dataset.yaml"
    if not yaml_path.exists():
        return DEFAULT_CLASS_NAMES, None, {}
    try:
        import yaml
    except ImportError:
        return DEFAULT_CLASS_NAMES, None, {}

    with yaml_path.open("r") as f:
        meta = yaml.safe_load(f) or {}
    names = meta.get("names", DEFAULT_CLASS_NAMES)
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    names = [str(n) for n in names] if names else DEFAULT_CLASS_NAMES
    fs = meta.get("sampling_frequency_hz")
    return names, float(fs) if fs is not None else None, meta


def dataset_preprocessing_summary(meta: dict, *, normalize: bool) -> str:
    generation = meta.get("generation_params") if isinstance(meta, dict) else {}
    generation = generation if isinstance(generation, dict) else {}
    post_band = generation.get("post_concat_bandpass")
    parts = [f"normalize={'zscore' if normalize else 'off'}"]
    if isinstance(post_band, dict) and post_band.get("enabled"):
        low = float(post_band.get("low_hz", 0.0))
        high = float(post_band.get("high_hz", 0.0))
        order = int(post_band.get("order", 0) or 0)
        parts.append(f"post-concat bandpass={low/1000:.0f}-{high/1000:.0f} kHz")
        if order:
            parts.append(f"order={order}")
    else:
        parts.append("post-concat bandpass=off")
    return " | ".join(parts)


def infer_decim_segment_length(data_dir: Path, native_length: int) -> int | None:
    yaml_path = data_dir / "dataset.yaml"
    if not yaml_path.exists():
        return None
    try:
        import yaml
    except ImportError:
        return None

    with yaml_path.open("r") as f:
        meta = yaml.safe_load(f) or {}
    signal_lengths = meta.get("signal_lengths") or {}
    source_segment = signal_lengths.get("source_segment")
    if source_segment is None:
        return None
    source_segment = int(source_segment)
    if 0 < source_segment < native_length and native_length % source_segment == 0:
        return source_segment
    return None


def build_visualization_transform(
    rec: dict,
    data_dir: Path,
) -> tuple[AdaptiveBandpassDecimate | None, float]:
    decim_factor = int(rec.get("decim_factor", 1) or 1)
    if decim_factor <= 1:
        return None, 1.0

    native_length = int(rec.get("native_length") or 65536)
    if "decim_segment_length" in rec:
        segment_length = rec.get("decim_segment_length")
    else:
        # Legacy decimation runs did not record this field and were trained
        # with the global FFT transform. Keep visualization checkpoint-faithful.
        segment_length = None
    if segment_length is None and rec.get("infer_decim_segment_length", False):
        segment_length = infer_decim_segment_length(data_dir, native_length)
    transform = AdaptiveBandpassDecimate(
        target_length=native_length // decim_factor,
        native_length=native_length,
        chunk_length=int(segment_length) if segment_length is not None else None,
    )
    return transform, float(decim_factor)


def _model_strides(model: torch.nn.Module) -> tuple[int, ...]:
    if hasattr(model, "strides"):
        return tuple(int(s) for s in model.strides)
    if hasattr(model, "stride"):
        return (int(model.stride),)
    if hasattr(model, "backbone") and hasattr(model.backbone, "strides"):
        return tuple(int(s) for s in model.backbone.strides)
    if hasattr(model, "backbone") and hasattr(model.backbone, "stride"):
        return (int(model.backbone.stride),)
    raise AttributeError("Could not infer model stride(s) for decoder.")


def decode_model_output(
    out,
    *,
    head: str,
    model: torch.nn.Module,
    input_length: int,
    num_classes: int,
    score_thresh: float,
    nms_iou: float,
    max_per_signal: int,
) -> list[list[tuple[int, float, float, float]]]:
    strides = _model_strides(model)
    if head == "yolo":
        return decode_predictions(
            out,
            input_length=input_length,
            stride=strides[-1],
            num_classes=num_classes,
            score_thresh=score_thresh,
            nms_iou=nms_iou,
            max_per_signal=max_per_signal,
        )
    if head == "fcos":
        return decode_fcos_predictions(
            out,
            strides=strides,
            input_length=input_length,
            num_classes=num_classes,
            score_thresh=score_thresh,
            nms_iou=nms_iou,
            max_per_signal=max_per_signal,
        )
    if head == "detr":
        return decode_detr_predictions(
            out,
            input_length=input_length,
            num_classes=num_classes,
            score_thresh=score_thresh,
            max_per_signal=max_per_signal,
        )
    raise ValueError(f"Unsupported detection head: {head!r}")


def targets_to_ground_truth(
    targets: torch.Tensor,
    input_length: int,
) -> list[dict[str, float | int]]:
    gt: list[dict[str, float | int]] = []
    if targets.numel() == 0:
        return gt
    for row in targets:
        cid = int(row[0].item())
        center = float(row[1].item()) * input_length
        width = float(row[2].item()) * input_length
        start = max(0.0, center - width / 2.0)
        end = min(float(input_length), center + width / 2.0)
        gt.append({"class_id": cid, "start": start, "end": end})
    return gt


def predictions_to_rows(
    preds: Sequence[tuple[int, float, float, float]],
    input_length: int,
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for cid, score, left, right in preds:
        rows.append({
            "class_id": int(cid),
            "score": float(score),
            "start": max(0.0, min(float(input_length), float(left))),
            "end": max(0.0, min(float(input_length), float(right))),
        })
    return rows


def _x_values(length: int, x_axis: str, sampling_frequency_hz: float | None) -> tuple[np.ndarray, str]:
    x = np.arange(length, dtype=np.float32)
    if x_axis == "ms":
        if sampling_frequency_hz is None:
            raise ValueError("--x-axis ms requires sampling_frequency_hz in dataset.yaml")
        return x / sampling_frequency_hz * 1000.0, "Time (ms)"
    return x, "Sample index"


def _scale_x(value: float, length: int, x_axis: str, sampling_frequency_hz: float | None) -> float:
    if x_axis == "ms":
        if sampling_frequency_hz is None:
            raise ValueError("--x-axis ms requires sampling_frequency_hz in dataset.yaml")
        return value / sampling_frequency_hz * 1000.0
    return value


def _class_name(class_id: int, class_names: Sequence[str]) -> str:
    if 0 <= class_id < len(class_names):
        return class_names[class_id]
    return f"class {class_id}"


def resolve_class_filter(class_filter: str, class_names: Sequence[str]) -> int | None:
    value = class_filter.strip()
    if value.lower() in {"all", "any", "*"}:
        return None
    if value.isdigit():
        class_id = int(value)
        if 0 <= class_id < len(class_names):
            return class_id
        raise ValueError(f"Unknown class id {class_id}; valid range is 0..{len(class_names) - 1}")
    for idx, name in enumerate(class_names):
        if value.lower() == name.lower():
            return idx
    raise ValueError(
        f"Unknown class filter {class_filter!r}; use one of: all, "
        + ", ".join(class_names)
    )


def sample_matches_class(targets: torch.Tensor, class_id: int | None) -> bool:
    if class_id is None:
        return True
    if targets.numel() == 0:
        return False
    return bool((targets[:, 0].to(torch.long) == int(class_id)).any().item())


def plot_signal(
    ax,
    signal: np.ndarray,
    ground_truth: Sequence[dict[str, float | int]],
    predictions: Sequence[dict[str, float | int]],
    *,
    title: str,
    class_names: Sequence[str],
    x_axis: str,
    sampling_frequency_hz: float | None,
) -> None:
    x, xlabel = _x_values(len(signal), x_axis, sampling_frequency_hz)
    signal_max = float(np.max(np.abs(signal))) if signal.size else 1.0
    signal_max = max(signal_max, 1e-6)
    y_min = -signal_max * 1.25
    y_max = signal_max * 1.25

    ax.plot(x, signal, color="#1f77b4", linewidth=0.8, alpha=0.85)

    for gt in ground_truth:
        start = _scale_x(float(gt["start"]), len(signal), x_axis, sampling_frequency_hz)
        end = _scale_x(float(gt["end"]), len(signal), x_axis, sampling_frequency_hz)
        width = max(0.0, end - start)
        ax.add_patch(patches.Rectangle(
            (start, 0.0), width, y_max,
            linewidth=0, facecolor="green", alpha=0.20, zorder=0,
        ))
        center = start + width / 2.0
        ax.axvline(center, color="green", linewidth=1.4, alpha=0.8, ymin=0.5, ymax=1.0)
        ax.text(
            center, y_max * 0.84, _class_name(int(gt["class_id"]), class_names),
            ha="center", va="top", fontsize=7, color="green",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="green", alpha=0.55),
        )

    for pred in predictions:
        start = _scale_x(float(pred["start"]), len(signal), x_axis, sampling_frequency_hz)
        end = _scale_x(float(pred["end"]), len(signal), x_axis, sampling_frequency_hz)
        width = max(0.0, end - start)
        score = float(pred.get("score", 0.0))
        ax.add_patch(patches.Rectangle(
            (start, y_min), width, -y_min,
            linewidth=0, facecolor="red", alpha=0.18, zorder=0,
        ))
        center = start + width / 2.0
        ax.axvline(center, color="red", linewidth=1.4, alpha=0.8, ymin=0.0, ymax=0.5)
        label = f"{_class_name(int(pred['class_id']), class_names)} {score:.0%}"
        ax.text(
            center, y_min * 0.92, label,
            ha="center", va="bottom", fontsize=7, fontweight="bold", color="red",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="red", alpha=0.55),
        )

    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Amplitude", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.2, linestyle="--")
    ax.set_xlim(float(x[0]), float(x[-1]) if len(x) else 1.0)
    ax.set_ylim(y_min, y_max)


def collect_samples_and_predictions(
    *,
    model: torch.nn.Module,
    dataset: YoloSignalDataset,
    device: torch.device,
    start_index: int,
    n_samples: int,
    class_filter_id: int | None,
    head: str,
    input_length: int,
    num_classes: int,
    score_thresh: float,
    nms_iou: float,
    max_per_signal: int,
) -> list[dict]:
    model.train(False)
    rows = []
    idx = start_index
    with torch.no_grad():
        while idx < len(dataset) and len(rows) < n_samples:
            signal_t, targets = dataset[idx]
            if not sample_matches_class(targets, class_filter_id):
                idx += 1
                continue
            signal_batch = signal_t.unsqueeze(0).to(device)
            out = model(signal_batch)
            decoded = decode_model_output(
                out,
                head=head,
                model=model,
                input_length=input_length,
                num_classes=num_classes,
                score_thresh=score_thresh,
                nms_iou=nms_iou,
                max_per_signal=max_per_signal,
            )[0]
            rows.append({
                "filename": dataset.signal_files[idx].stem,
                "signal": signal_t.squeeze(0).cpu().numpy(),
                "ground_truth": targets_to_ground_truth(targets, input_length),
                "predictions": predictions_to_rows(decoded, input_length),
            })
            idx += 1
    return rows


def render_samples_figure(
    samples: Sequence[dict],
    *,
    class_names: Sequence[str],
    x_axis: str,
    sampling_frequency_hz: float | None,
    preprocessing_summary: str,
    page_title: str | None = None,
) -> plt.Figure:
    n_cols = 2
    n_rows = int(np.ceil(len(samples) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.2 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for ax, sample in zip(axes_flat, samples):
        title = (
            f"{sample['filename']} | "
            f"GT: {len(sample['ground_truth'])} | Pred: {len(sample['predictions'])}"
        )
        plot_signal(
            ax,
            sample["signal"],
            sample["ground_truth"],
            sample["predictions"],
            title=title,
            class_names=class_names,
            x_axis=x_axis,
            sampling_frequency_hz=sampling_frequency_hz,
        )
    for ax in axes_flat[len(samples):]:
        ax.set_visible(False)

    custom_lines = [
        Line2D([0], [0], color="#1f77b4", linewidth=1.5, label="Signal"),
        Line2D([0], [0], color="green", linewidth=2, label="Ground truth", alpha=0.7),
        Line2D([0], [0], color="red", linewidth=2, label="Prediction", alpha=0.7),
    ]
    fig.legend(handles=custom_lines, loc="upper right", fontsize=9)
    suptitle = preprocessing_summary
    if page_title:
        suptitle = f"{page_title} | {suptitle}"
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    return fig


def write_visualization_output(
    samples: Sequence[dict],
    *,
    output_file: Path,
    samples_per_page: int,
    page_title_prefix: str | None,
    class_names: Sequence[str],
    x_axis: str,
    sampling_frequency_hz: float | None,
    preprocessing_summary: str,
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.suffix.lower() != ".pdf":
        fig = render_samples_figure(
            samples,
            class_names=class_names,
            x_axis=x_axis,
            sampling_frequency_hz=sampling_frequency_hz,
            preprocessing_summary=preprocessing_summary,
        )
        fig.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved visualization to {output_file}")
        return

    if samples_per_page <= 0:
        raise ValueError("--samples-per-page must be positive for PDF output.")
    page_count = int(np.ceil(len(samples) / samples_per_page))
    with PdfPages(output_file) as pdf:
        for page_idx, start in enumerate(range(0, len(samples), samples_per_page), start=1):
            page_samples = samples[start:start + samples_per_page]
            page_title = f"page {page_idx}/{page_count}"
            if page_title_prefix:
                page_title = f"{page_title_prefix} | {page_title}"
            fig = render_samples_figure(
                page_samples,
                class_names=class_names,
                x_axis=x_axis,
                sampling_frequency_hz=sampling_frequency_hz,
                preprocessing_summary=preprocessing_summary,
                page_title=page_title,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print(
        f"Saved visualization to {output_file} "
        f"({len(samples)} samples, {page_count} pages)"
    )


def main() -> None:
    args = parse_args()
    if args.n_samples <= 0:
        raise ValueError("--n-samples must be positive.")
    if args.output_file.suffix.lower() == ".pdf" and args.samples_per_page <= 0:
        raise ValueError("--samples-per-page must be positive for PDF output.")
    rec = load_run_record(args.run_json)
    class_names, sampling_frequency_hz, dataset_meta = load_dataset_metadata(args.data_dir)
    decim_transform, fs_divisor = build_visualization_transform(rec, args.data_dir)
    if sampling_frequency_hz is not None:
        sampling_frequency_hz = sampling_frequency_hz / fs_divisor
    num_classes = int(rec.get("num_classes", len(class_names)) or len(class_names))
    class_filter_id = resolve_class_filter(args.class_filter, class_names)
    head = str(rec.get("head", "yolo")).lower()
    score_thresh = float(args.score_thresh if args.score_thresh is not None else rec.get("score_thresh", 0.3))
    nms_iou = float(args.nms_iou if args.nms_iou is not None else rec.get("nms_iou", 0.5))

    device_str = args.device
    if device_str is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    split_root = args.data_dir / args.split
    dataset = YoloSignalDataset(
        split_root, normalize=args.normalize, augment=False,
        transform=decim_transform,
    )
    if args.start_index < 0 or args.start_index >= len(dataset):
        raise ValueError(f"--start-index must be in [0, {len(dataset) - 1}], got {args.start_index}")

    input_length = int(rec.get("input_length") or dataset[0][0].shape[-1])
    model = rebuild_model(rec, num_classes=num_classes).to(device)
    load_visualization_checkpoint(model, args.checkpoint, args.run_json)
    model = model.to(device)

    samples = collect_samples_and_predictions(
        model=model,
        dataset=dataset,
        device=device,
        start_index=args.start_index,
        n_samples=args.n_samples,
        class_filter_id=class_filter_id,
        head=head,
        input_length=input_length,
        num_classes=num_classes,
        score_thresh=score_thresh,
        nms_iou=nms_iou,
        max_per_signal=args.max_per_signal,
    )
    if not samples:
        raise RuntimeError("No samples selected for visualization.")

    write_visualization_output(
        samples,
        output_file=args.output_file,
        samples_per_page=args.samples_per_page,
        page_title_prefix=args.page_title_prefix,
        class_names=class_names,
        x_axis=args.x_axis,
        sampling_frequency_hz=sampling_frequency_hz,
        preprocessing_summary=dataset_preprocessing_summary(
            dataset_meta, normalize=args.normalize
        ),
    )


if __name__ == "__main__":
    try:
        main()
    except CheckpointLoadError as exc:
        raise SystemExit(f"Error: {exc}")
