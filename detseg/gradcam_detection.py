"""Post-hoc Grad-CAM visualisations for 1D detection runs.

This module rebuilds a finished detection run from its JSON, loads the best
checkpoint, mines false negatives / false positives on a dataset split, and
saves 1D Grad-CAM overlays.  It intentionally lives outside the training loop:
the goal is model debugging, not benchmark bookkeeping.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from dataclasses import dataclass
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from detseg.data import AdaptiveBandpassDecimate, YoloSignalDataset
from detseg.metrics.decode import decode_predictions, iou_1d
from detseg.metrics.decode_detr import decode_detr_predictions
from detseg.metrics.decode_fcos import decode_fcos_predictions
from detseg.postprocess import load_checkpoint_into, rebuild_model


NUM_CLASSES = 3
CLASS_NAMES = ("2um", "4um", "10um")
CLASS_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


@dataclass(frozen=True)
class Interval:
    class_id: int
    score: float | None
    left: float
    right: float

    @property
    def center(self) -> float:
        return 0.5 * (self.left + self.right)


@dataclass(frozen=True)
class MissCase:
    kind: str
    sample_index: int
    class_id: int
    target_interval: Interval
    predictions: list[Interval]
    ground_truth: list[Interval]
    score: float
    iou: float | None


class GradCAM1D:
    """Feature-pyramid Grad-CAM for P1 detection models."""

    def __init__(self, model: nn.Module) -> None:
        if not hasattr(model, "backbone") or not hasattr(model.backbone, "projections"):
            raise AttributeError("GradCAM1D expects a detector with backbone.projections")
        self.model = model
        self.activations: dict[int, torch.Tensor] = {}
        self.gradients: dict[int, torch.Tensor] = {}
        self._handles = []
        for level, layer in enumerate(model.backbone.projections):
            self._handles.append(layer.register_forward_hook(self._save_activation(level)))
            self._handles.append(layer.register_full_backward_hook(self._save_gradient(level)))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _save_activation(self, level: int):
        def hook(_module, _inputs, output):
            self.activations[level] = output

        return hook

    def _save_gradient(self, level: int):
        def hook(_module, _grad_input, grad_output):
            self.gradients[level] = grad_output[0]

        return hook

    def compute(
        self,
        signal: torch.Tensor,
        target_fn,
        level_hint: int | None,
        input_length: int,
    ) -> tuple[np.ndarray, dict]:
        self.activations.clear()
        self.gradients.clear()
        self.model.zero_grad(set_to_none=True)

        out = self.model(signal)
        target, selected_level, target_meta = target_fn(out)
        if target.ndim != 0:
            target = target.sum()
        target.backward()

        level = selected_level if selected_level is not None else level_hint
        if level is None:
            level = max(self.activations)
        if level not in self.activations or level not in self.gradients:
            raise RuntimeError(f"missing Grad-CAM tensors for pyramid level {level}")

        acts = self.activations[level]
        grads = self.gradients[level]
        weights = grads.mean(dim=-1, keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_length, mode="linear", align_corners=False)
        cam_1d = cam[0, 0]
        cam_1d = cam_1d - cam_1d.min()
        denom = cam_1d.max().clamp_min(1e-12)
        cam_1d = cam_1d / denom
        meta = {"level": int(level), **target_meta}
        return cam_1d.detach().cpu().numpy(), meta


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-json", type=str, required=True,
                   help="Training result JSON from <output_dir>/runs.")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Checkpoint path. Defaults to sibling output_dir/{run_tag}_best.pth.")
    p.add_argument("--data-dir", type=str, default=None,
                   help="YOLO dataset root. Defaults to the JSON dataset field.")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Root for gradcam outputs. Defaults to the run JSON grandparent.")
    p.add_argument("--max-samples", type=int, default=25,
                   help="Maximum miss cases to render.")
    p.add_argument("--start-index", type=int, default=0,
                   help="First dataset index to inspect.")
    p.add_argument("--scan-limit", type=int, default=None,
                   help="Maximum dataset samples to scan before rendering.")
    p.add_argument("--score-thresh", type=float, default=None,
                   help="Decode threshold. Defaults to JSON score_thresh or 0.3.")
    p.add_argument("--nms-iou", type=float, default=None,
                   help="NMS IoU. Defaults to JSON nms_iou or 0.5.")
    p.add_argument("--iou-thresh", type=float, default=0.5,
                   help="IoU threshold for TP/FP/FN matching.")
    p.add_argument("--include-tp", action="store_true",
                   help="Also render true positives after miss cases.")
    p.add_argument("--case-kind", choices=["all", "fp", "fn", "tp"], default="all",
                   help="Restrict rendered cases to one type. Default keeps all mined cases.")
    p.add_argument("--plot-mode", choices=["overview", "zoom", "both"], default="both",
                   help="PNG layout: full signal, target zoom, or both panels.")
    p.add_argument("--zoom-factor", type=float, default=6.0,
                   help="Zoom half-window is based on the target interval width.")
    p.add_argument("--max-context-preds", type=int, default=12,
                   help="Maximum prediction bars drawn as context to avoid clutter.")
    p.add_argument("--cam-cmap", type=str, default="YlOrRd",
                   help="Matplotlib sequential colormap for the Grad-CAM overlay.")
    p.add_argument("--cam-scale", choices=["compact", "none", "colorbar"], default="compact",
                   help="Show no CAM scale, a compact low-high focus strip, or a full colorbar.")
    p.add_argument("--cam-gamma", type=float, default=0.7,
                   help="Gamma applied to displayed CAM after percentile clipping; <1 highlights high-focus regions.")
    p.add_argument("--cam-alpha-overview", type=float, default=0.28,
                   help="Maximum Grad-CAM overlay opacity in the overview panel.")
    p.add_argument("--cam-alpha-zoom", type=float, default=0.45,
                   help="Maximum Grad-CAM overlay opacity in the zoom panel.")
    p.add_argument("--dpi", type=int, default=180,
                   help="PNG resolution.")
    p.add_argument("--device", type=str, default=None,
                   help="cpu/cuda override. Defaults to cuda if available.")
    return p


def _read_json(path: pathlib.Path) -> dict:
    with path.open("r") as f:
        return json.load(f)


def _default_checkpoint(run_json: pathlib.Path, rec: dict) -> pathlib.Path:
    output_dir = run_json.parent.parent
    return output_dir / f"{rec['run_tag']}_best.pth"


def _default_output_dir(run_json: pathlib.Path) -> pathlib.Path:
    if run_json.parent.name == "runs":
        return run_json.parent.parent
    return run_json.parent


def _targets_to_intervals(targets: torch.Tensor, input_length: int) -> list[Interval]:
    rows: list[Interval] = []
    for row in targets:
        cid = int(row[0].item())
        center = float(row[1].item()) * input_length
        width = float(row[2].item()) * input_length
        rows.append(Interval(cid, None, center - width / 2.0, center + width / 2.0))
    return rows


def _preds_to_intervals(preds: Sequence[tuple[int, float, float, float]]) -> list[Interval]:
    return [Interval(int(c), float(s), float(l), float(r)) for c, s, l, r in preds]


def _pair_iou(a: Interval, b: Interval) -> float:
    boxes = torch.tensor([[a.left, a.right], [b.left, b.right]], dtype=torch.float32)
    return float(iou_1d(boxes[:1], boxes[1:]).item())


def _match_cases(
    sample_index: int,
    preds: list[Interval],
    gts: list[Interval],
    iou_thresh: float,
    include_tp: bool,
) -> list[MissCase]:
    pred_order = sorted(range(len(preds)), key=lambda i: preds[i].score or 0.0, reverse=True)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    cases: list[MissCase] = []

    for pi in pred_order:
        pred = preds[pi]
        candidates = [
            (gi, _pair_iou(pred, gt))
            for gi, gt in enumerate(gts)
            if gi not in matched_gt and gt.class_id == pred.class_id
        ]
        if not candidates:
            continue
        gi, best_iou = max(candidates, key=lambda item: item[1])
        if best_iou >= iou_thresh:
            matched_pred.add(pi)
            matched_gt.add(gi)
            if include_tp:
                cases.append(MissCase(
                    "tp", sample_index, pred.class_id, pred, preds, gts,
                    float(pred.score or 0.0), best_iou,
                ))

    for pi, pred in enumerate(preds):
        if pi not in matched_pred:
            cases.append(MissCase(
                "fp", sample_index, pred.class_id, pred, preds, gts,
                float(pred.score or 0.0), None,
            ))
    for gi, gt in enumerate(gts):
        if gi not in matched_gt:
            nearby = [
                _pair_iou(pred, gt)
                for pred in preds
                if pred.class_id == gt.class_id
            ]
            cases.append(MissCase(
                "fn", sample_index, gt.class_id, gt, preds, gts,
                1.0 - max(nearby, default=0.0), max(nearby, default=0.0),
            ))

    priority = {"fp": 0, "fn": 1, "tp": 2}
    cases.sort(key=lambda c: (priority.get(c.kind, 9), -c.score))
    return cases


def _decode_output(out, rec: dict, input_length: int, score_thresh: float, nms_iou: float):
    head = rec.get("head", "yolo")
    num_classes = int(rec.get("num_classes", NUM_CLASSES))
    if head == "yolo":
        stride = int(rec.get("stride") or rec.get("strides", [32])[-1])
        return decode_predictions(
            out, input_length=input_length, stride=stride,
            num_classes=num_classes, score_thresh=score_thresh, nms_iou=nms_iou,
        )[0]
    if head == "fcos":
        strides = tuple(int(s) for s in rec.get("strides", [8, 16, 32]))
        return decode_fcos_predictions(
            out, strides=strides, input_length=input_length,
            num_classes=num_classes, score_thresh=score_thresh, nms_iou=nms_iou,
        )[0]
    if head == "detr":
        return decode_detr_predictions(
            out, input_length=input_length, num_classes=num_classes,
            score_thresh=score_thresh,
        )[0]
    raise ValueError(f"unsupported head {head!r}")


def _target_fn_for_case(case: MissCase, rec: dict, input_length: int):
    head = rec.get("head", "yolo")
    class_id = int(case.class_id)
    center = float(case.target_interval.center)

    if head == "yolo":
        stride = int(rec.get("stride") or rec.get("strides", [32])[-1])

        def target_fn(out):
            idx = int(round(center / float(stride)))
            idx = max(0, min(idx, out.shape[-1] - 1))
            scalar = out[0, 0, idx] + out[0, 1 + class_id, idx]
            return scalar, None, {"target_index": idx, "target_class": class_id}

        return target_fn, None

    if head == "fcos":
        strides = tuple(int(s) for s in rec.get("strides", [8, 16, 32]))

        def target_fn(out):
            best = None
            for level, stride in enumerate(strides):
                length = out["cls_logits"][level].shape[-1]
                coords = (torch.arange(length, device=out["cls_logits"][level].device) + 0.5) * stride
                idx = int(torch.argmin(torch.abs(coords - center)).item())
                dist = abs(float(coords[idx].item()) - center)
                if best is None or dist < best[0]:
                    best = (dist, level, idx)
            assert best is not None
            _, level, idx = best
            scalar = (
                out["cls_logits"][level][0, class_id, idx]
                + out["centernesses"][level][0, 0, idx]
            )
            return scalar, level, {
                "target_index": int(idx),
                "target_class": class_id,
                "target_stride": int(strides[level]),
            }

        return target_fn, None

    if head == "detr":
        def target_fn(out):
            logits = out["class_logits"][0, :, class_id]
            if case.kind in {"fp", "tp"}:
                boxes = out["boxes"][0]
                pred_centers = boxes[:, 0] * float(input_length)
                scores = torch.softmax(out["class_logits"][0], dim=-1)[:, class_id]
                dist_penalty = torch.abs(pred_centers - center) / max(float(input_length), 1.0)
                q = int(torch.argmax(scores - dist_penalty).item())
            else:
                q = int(torch.argmax(logits).item())
            return logits[q], None, {"target_query": q, "target_class": class_id}

        return target_fn, None

    raise ValueError(f"unsupported head {head!r}")


def _collect_cases(
    model: nn.Module,
    dataset: YoloSignalDataset,
    rec: dict,
    device: torch.device,
    input_length: int,
    score_thresh: float,
    nms_iou: float,
    iou_thresh: float,
    include_tp: bool,
    start_index: int,
    scan_limit: int | None,
) -> list[MissCase]:
    model.eval()
    cases: list[MissCase] = []
    end = len(dataset) if scan_limit is None else min(len(dataset), start_index + scan_limit)
    with torch.no_grad():
        for idx in range(start_index, end):
            signal, target = dataset[idx]
            out = model(signal.unsqueeze(0).to(device))
            preds = _preds_to_intervals(
                _decode_output(out, rec, input_length, score_thresh, nms_iou)
            )
            gts = _targets_to_intervals(target, input_length)
            cases.extend(_match_cases(idx, preds, gts, iou_thresh, include_tp))
    priority = {"fp": 0, "fn": 1, "tp": 2}
    cases.sort(key=lambda c: (priority.get(c.kind, 9), -c.score))
    return cases


def _interval_close(a: Interval, b: Interval, tol: float = 1e-3) -> bool:
    return (
        a.class_id == b.class_id
        and abs(a.left - b.left) <= tol
        and abs(a.right - b.right) <= tol
    )


def _is_target_interval(interval: Interval, case: MissCase) -> bool:
    return _interval_close(interval, case.target_interval)


def _select_context_predictions(case: MissCase, max_context: int) -> list[Interval]:
    if max_context <= 0:
        return []
    target = case.target_interval
    selected: list[Interval] = []
    if case.kind in {"fp", "tp"}:
        selected.append(target)

    def rank(pred: Interval) -> tuple[int, float, float]:
        same_class = 0 if pred.class_id == target.class_id else 1
        dist = abs(pred.center - target.center)
        score = -(pred.score or 0.0)
        return same_class, dist, score

    for pred in sorted(case.predictions, key=rank):
        if any(_interval_close(pred, existing) for existing in selected):
            continue
        selected.append(pred)
        if len(selected) >= max_context:
            break
    return selected


def _zoom_bounds(case: MissCase, n: int, zoom_factor: float) -> tuple[float, float]:
    target = case.target_interval
    width = max(target.right - target.left, 1.0)
    context = max(width * float(zoom_factor), 256.0)
    left = max(0.0, target.center - context / 2.0)
    right = min(float(n), target.center + context / 2.0)
    if right - left < min(float(n), context):
        if left <= 0.0:
            right = min(float(n), left + context)
        elif right >= float(n):
            left = max(0.0, right - context)
    return left, right


def _robust_ylim(signal: np.ndarray, left: float, right: float, reserve_pred_lane: bool) -> tuple[float, float, float]:
    n = signal.shape[-1]
    li = int(max(0, min(n - 1, np.floor(left))))
    ri = int(max(li + 1, min(n, np.ceil(right))))
    view = signal[li:ri]
    ymin, ymax = np.percentile(view, [1, 99])
    if ymin == ymax:
        ymin, ymax = float(view.min()), float(view.max())
    span = max(float(ymax - ymin), 1e-6)
    if reserve_pred_lane:
        pred_y = ymin - 0.22 * span
        return pred_y - 0.12 * span, ymax + 0.10 * span, pred_y
    return ymin - 0.10 * span, ymax + 0.10 * span, ymin - 0.22 * span


def _cam_values_to_display(values: np.ndarray, *, gamma: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    return np.power(arr, max(float(gamma), 1e-6))


def _cam_display_rgba(
    values: np.ndarray,
    *,
    cmap: str,
    gamma: float,
    alpha: float,
) -> np.ndarray:
    disp = _cam_values_to_display(values, gamma=gamma)
    rgba = plt.get_cmap(cmap)(disp)
    rgba[..., 3] = float(alpha) * disp
    return rgba


def _draw_signal_cam(
    ax,
    signal: np.ndarray,
    cam: np.ndarray,
    left: float,
    right: float,
    *,
    cmap: str,
    alpha: float,
    gamma: float,
    reserve_pred_lane: bool,
) -> float:
    ylo, yhi, pred_y = _robust_ylim(signal, left, right, reserve_pred_lane)
    clip_hi = float(np.percentile(cam, 99.0))
    if clip_hi <= 1e-12:
        cam_norm = np.zeros_like(cam, dtype=np.float32)
    else:
        cam_norm = np.clip(cam / clip_hi, 0.0, 1.0)
    rgba = _cam_display_rgba(cam_norm, cmap=cmap, gamma=gamma, alpha=alpha)
    ax.imshow(
        rgba[np.newaxis, :, :],
        extent=(0, signal.shape[-1], ylo, yhi),
        aspect="auto",
        origin="lower",
        zorder=1,
        interpolation="nearest",
    )
    x = np.arange(signal.shape[-1])
    ax.plot(x, signal, color="#202020", linewidth=0.65, zorder=3)
    ax.set_xlim(left, right)
    ax.set_ylim(ylo, yhi)
    ax.margins(x=0)
    return pred_y


def _draw_intervals(
    ax,
    case: MissCase,
    *,
    pred_y: float,
    draw_predictions: Sequence[Interval],
    label_target: bool,
) -> None:
    ylo, yhi = ax.get_ylim()
    span = max(yhi - ylo, 1e-6)
    label_y = yhi - 0.08 * span
    gt_y = pred_y + 0.065 * span
    for gt in case.ground_truth:
        class_color = CLASS_COLORS[gt.class_id % len(CLASS_COLORS)]
        is_target = _is_target_interval(gt, case) and case.kind == "fn"
        ax.hlines(
            gt_y, gt.left, gt.right,
            color=class_color,
            linewidth=3.0 if is_target else 1.8,
            alpha=1.0 if is_target else 0.78,
            zorder=6,
        )
        ax.vlines(
            [gt.left, gt.right],
            gt_y - 0.014 * span, gt_y + 0.014 * span,
            color=class_color,
            linewidth=1.0 if is_target else 0.7,
            alpha=1.0 if is_target else 0.78,
            zorder=6,
        )
        if is_target:
            ax.axvline(gt.left, color="#111111", linewidth=1.2, alpha=0.95, zorder=7)
            ax.axvline(gt.right, color="#111111", linewidth=1.2, alpha=0.95, zorder=7)
            if label_target:
                ax.text(
                    gt.center, label_y,
                    f"missed GT {CLASS_NAMES[gt.class_id]}",
                    ha="center", va="top", fontsize=9, color="#111111",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              edgecolor="#111111", linewidth=0.8, alpha=0.88),
                    zorder=8,
                )

    for pred in draw_predictions:
        color = CLASS_COLORS[pred.class_id % len(CLASS_COLORS)]
        is_target = _is_target_interval(pred, case) and case.kind in {"fp", "tp"}
        ax.hlines(
            pred_y, pred.left, pred.right,
            color=color,
            linewidth=3.2 if is_target else 1.8,
            alpha=1.0 if is_target else 0.70,
            zorder=6,
        )
        ax.vlines(
            [pred.left, pred.right],
            pred_y - 0.018 * span, pred_y + 0.018 * span,
            color=color,
            linewidth=1.6 if is_target else 0.9,
            alpha=1.0 if is_target else 0.70,
            zorder=6,
        )
        if is_target and label_target:
            score = "" if pred.score is None else f" {pred.score:.2f}"
            ax.text(
                pred.center, pred_y + 0.06 * span,
                f"target P {CLASS_NAMES[pred.class_id]}{score}",
                ha="center", va="bottom", fontsize=9, color="#111111",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor=color, linewidth=1.0, alpha=0.90),
                zorder=8,
            )


def _add_side_panel(
    fig,
    case: MissCase,
    rec: dict,
    meta: dict,
    *,
    max_context_preds: int,
    plot_options: dict,
) -> None:
    from matplotlib.lines import Line2D

    score = f"{case.score:.3f}"
    iou = "n/a" if case.iou is None else f"{case.iou:.3f}"
    target = case.target_interval
    text = (
        f"{rec.get('backbone')} + {rec.get('head', 'yolo')}\n"
        f"sample {case.sample_index} | {case.kind.upper()} | {CLASS_NAMES[case.class_id]}\n"
        f"score {score} | IoU {iou} | CAM level {meta.get('level')}\n"
        f"target [{target.left:.0f}, {target.right:.0f}]\n"
        f"context predictions shown: <= {max_context_preds}\n"
        "upper bars: GT | lower bars: predictions"
    )
    fig.text(
        0.815, 0.92, text,
        ha="left", va="top", fontsize=9, linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                  edgecolor="#BBBBBB", linewidth=0.8, alpha=0.96),
    )

    handles = [
        Line2D([0], [0], color="#222222", lw=0.8, label="signal"),
        Line2D([0], [0], color="#111111", lw=2.2, label="explained target"),
        Line2D([0], [0], color="#666666", lw=2.4, label="GT bar (upper lane)"),
        Line2D([0], [0], color="#666666", lw=1.6, alpha=0.70, label="prediction bar (lower lane)"),
    ]
    for cid, name in enumerate(CLASS_NAMES):
        handles.append(Line2D([0], [0], color=CLASS_COLORS[cid], lw=3, label=f"{name} class bar"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.815, 0.47),
        frameon=False,
        fontsize=8,
        handlelength=1.8,
    )
    _add_cam_scale(fig, plot_options)


def _add_cam_scale(fig, plot_options: dict) -> None:
    mode = plot_options.get("cam_scale", "compact")
    if mode == "none":
        return
    cmap = plot_options.get("cam_cmap", "YlOrRd")
    gamma = float(plot_options.get("cam_gamma", 0.7))
    alpha = float(plot_options.get("cam_alpha_zoom", 0.45))
    grad = np.linspace(0.0, 1.0, 256)
    grad_rgba = _cam_display_rgba(grad, cmap=cmap, gamma=gamma, alpha=alpha)
    if mode == "compact":
        ax = fig.add_axes([0.815, 0.225, 0.13, 0.030])
        ax.imshow(grad_rgba[np.newaxis, :, :], aspect="auto", origin="lower")
        ax.set_axis_off()
        fig.text(0.815, 0.265, "Displayed focus", ha="left", va="bottom", fontsize=8)
        fig.text(0.815, 0.217, "low", ha="left", va="top", fontsize=7, color="#555555")
        fig.text(0.945, 0.217, "high", ha="right", va="top", fontsize=7, color="#555555")
        return
    if mode == "colorbar":
        ax = fig.add_axes([0.815, 0.215, 0.135, 0.026])
        ax.imshow(grad_rgba[np.newaxis, :, :], aspect="auto", origin="lower")
        ax.set_yticks([])
        ax.set_xticks([0, 64, 128, 192, 255])
        ax.set_xticklabels(["0", ".25", ".5", ".75", "1"], fontsize=7)
        ax.tick_params(axis="x", length=2, pad=1)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        fig.text(0.815, 0.252, "Displayed focus (relative)", ha="left", va="bottom", fontsize=8)


def _plot_case(
    path: pathlib.Path,
    signal: np.ndarray,
    cam: np.ndarray,
    case: MissCase,
    rec: dict,
    meta: dict,
    plot_options: dict,
) -> None:
    mode = plot_options["plot_mode"]
    cmap = plot_options["cam_cmap"]
    gamma = float(plot_options["cam_gamma"])
    max_context = int(plot_options["max_context_preds"])
    n = signal.shape[-1]
    draw_preds = _select_context_predictions(case, max_context)

    if mode == "both":
        fig, axes = plt.subplots(2, 1, figsize=(14.4, 6.2), sharey=False)
        fig.subplots_adjust(left=0.055, right=0.79, top=0.94, bottom=0.09, hspace=0.24)
        panels = [("overview", axes[0], (0.0, float(n))), ("zoom", axes[1], _zoom_bounds(case, n, plot_options["zoom_factor"]))]
    else:
        fig, ax = plt.subplots(figsize=(14.4, 4.2 if mode == "zoom" else 3.8))
        fig.subplots_adjust(left=0.055, right=0.79, top=0.90, bottom=0.15)
        bounds = _zoom_bounds(case, n, plot_options["zoom_factor"]) if mode == "zoom" else (0.0, float(n))
        panels = [(mode, ax, bounds)]

    for panel_name, ax, bounds in panels:
        left, right = bounds
        pred_y = _draw_signal_cam(
            ax, signal, cam, left, right,
            cmap=cmap,
            alpha=(
                float(plot_options["cam_alpha_overview"])
                if panel_name == "overview"
                else float(plot_options["cam_alpha_zoom"])
            ),
            gamma=gamma,
            reserve_pred_lane=True,
        )
        _draw_intervals(
            ax, case, pred_y=pred_y, draw_predictions=draw_preds,
            label_target=(panel_name == "zoom" or mode != "both"),
        )
        target = case.target_interval
        if panel_name == "overview":
            ax.axvline(target.center, color="#111111", linewidth=1.0, alpha=0.9, zorder=7)
            ax.set_title("Overview", loc="left", fontsize=10, fontweight="bold")
        else:
            ax.set_title("Target zoom", loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("normalized signal")
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.5, alpha=0.6)

    panels[-1][1].set_xlabel("Input sample")
    _add_side_panel(
        fig, case, rec, meta,
        max_context_preds=max_context,
        plot_options=plot_options,
    )
    fig.savefig(path, dpi=int(plot_options["dpi"]))
    plt.close(fig)


def _write_npz(
    path: pathlib.Path,
    signal: np.ndarray,
    cam: np.ndarray,
    case: MissCase,
    meta: dict,
    plot_options: dict | None = None,
) -> None:
    preds = np.asarray(
        [[p.class_id, -1.0 if p.score is None else p.score, p.left, p.right] for p in case.predictions],
        dtype=np.float32,
    )
    gts = np.asarray(
        [[g.class_id, g.left, g.right] for g in case.ground_truth],
        dtype=np.float32,
    )
    np.savez_compressed(
        path,
        signal=signal.astype(np.float32),
        cam=cam.astype(np.float32),
        predictions=preds,
        ground_truth=gts,
        kind=case.kind,
        sample_index=case.sample_index,
        class_id=case.class_id,
        score=case.score,
        iou=-1.0 if case.iou is None else case.iou,
        meta=json.dumps({**meta, "plot_options": plot_options or {}}),
    )


def _write_summary(path: pathlib.Path, rows: list[dict]) -> None:
    fieldnames = [
        "sample_index", "kind", "class_id", "class_name", "score", "iou",
        "cam_level", "target_index", "target_query", "png", "npz",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_dataset_transform(rec: dict):
    decim_factor = int(rec.get("decim_factor", 1) or 1)
    if decim_factor <= 1:
        return None
    native_length = int(rec.get("native_length", 65536) or 65536)
    chunk = rec.get("decim_segment_length")
    return AdaptiveBandpassDecimate(
        target_length=native_length // decim_factor,
        native_length=native_length,
        chunk_length=None if chunk is None else int(chunk),
    )


def main(argv: Sequence[str] | None = None) -> None:
    global CLASS_NAMES, NUM_CLASSES
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    run_json = pathlib.Path(args.run_json)
    rec = _read_json(run_json)
    checkpoint = pathlib.Path(args.checkpoint) if args.checkpoint else _default_checkpoint(run_json, rec)
    if isinstance(rec.get("class_names"), list) and rec["class_names"]:
        CLASS_NAMES = tuple(str(name) for name in rec["class_names"])
        NUM_CLASSES = len(CLASS_NAMES)
    else:
        NUM_CLASSES = int(rec.get("num_classes", NUM_CLASSES))
    data_dir = pathlib.Path(
        args.data_dir or rec.get("dataset", "data/yolo/canonical/yolo_dataset_v3")
    )
    root_out = pathlib.Path(args.output_dir) if args.output_dir else _default_output_dir(run_json)
    out_dir = root_out / "gradcam" / rec["run_tag"] / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = rebuild_model(rec, num_classes=int(rec.get("num_classes", NUM_CLASSES)))
    load_checkpoint_into(model, checkpoint)
    model.to(device)
    model.eval()

    dataset = YoloSignalDataset(
        data_dir / args.split, augment=False,
        transform=_build_dataset_transform(rec),
    )
    input_length = int(rec.get("input_length") or dataset[0][0].shape[-1])
    score_thresh = float(args.score_thresh if args.score_thresh is not None else rec.get("score_thresh", 0.3))
    nms_iou = float(args.nms_iou if args.nms_iou is not None else rec.get("nms_iou", 0.5))
    plot_options = {
        "plot_mode": args.plot_mode,
        "zoom_factor": float(args.zoom_factor),
        "max_context_preds": int(args.max_context_preds),
        "cam_cmap": args.cam_cmap,
        "cam_scale": args.cam_scale,
        "cam_gamma": float(args.cam_gamma),
        "cam_alpha_overview": float(args.cam_alpha_overview),
        "cam_alpha_zoom": float(args.cam_alpha_zoom),
        "dpi": int(args.dpi),
    }

    cases = _collect_cases(
        model, dataset, rec, device, input_length, score_thresh, nms_iou,
        args.iou_thresh, args.include_tp, args.start_index, args.scan_limit,
    )
    if args.case_kind != "all":
        cases = [case for case in cases if case.kind == args.case_kind]
    cases = cases[: max(args.max_samples, 0)]

    cam_engine = GradCAM1D(model)
    rows: list[dict] = []
    try:
        for n, case in enumerate(cases):
            signal_t, _target = dataset[case.sample_index]
            signal_batch = signal_t.unsqueeze(0).to(device)
            target_fn, level_hint = _target_fn_for_case(case, rec, input_length)
            cam, meta = cam_engine.compute(signal_batch, target_fn, level_hint, input_length)
            signal_np = signal_t.squeeze(0).detach().cpu().numpy()
            stem = f"sample_{case.sample_index:05d}_{n:03d}_{case.kind}_{CLASS_NAMES[case.class_id]}"
            png_path = out_dir / f"{stem}.png"
            npz_path = out_dir / f"{stem}.npz"
            _plot_case(png_path, signal_np, cam, case, rec, meta, plot_options)
            _write_npz(npz_path, signal_np, cam, case, meta, plot_options)
            rows.append({
                "sample_index": case.sample_index,
                "kind": case.kind,
                "class_id": case.class_id,
                "class_name": CLASS_NAMES[case.class_id],
                "score": f"{case.score:.6f}",
                "iou": "" if case.iou is None else f"{case.iou:.6f}",
                "cam_level": meta.get("level", ""),
                "target_index": meta.get("target_index", ""),
                "target_query": meta.get("target_query", ""),
                "png": str(png_path),
                "npz": str(npz_path),
            })
    finally:
        cam_engine.close()

    summary_path = out_dir / "summary.csv"
    _write_summary(summary_path, rows)
    print(f"Grad-CAM cases rendered: {len(rows)}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
