"""Publication figures for the P1 detection/segmentation benchmark.

Ports four figure generators originally authored for P0's particle-zoo
benchmark (`P0/benchmark_zoo.py`, `P0/scripts/plot_acc_length.py`) and
retools them against P1's artefact schema (`artifacts/SMI_Detection_CNN_transformers/*/detseg_output*/summary.csv`
+ `artifacts/SMI_Detection_CNN_transformers/*/detseg_output*/runs/*.json`). Kept self-contained so P1 does not
depend on P0 at import time.

Figures produced
----------------
1. ``error_rate_latency.pdf``
   Zoo error-rate (``1 − test_mAP@0.5``, log scale) vs median inference
   latency (log). One marker per (model, seed). Pareto front in
   error-rate space with numbered badges + side-key. Kernel-launch
   floor band and iso-accuracy guides carried over from P0's
   ``generate_pareto_latency_focus``.

2. ``accuracy_size_grid.pdf``
   Small-multiples grid of accuracy vs model size (MB) per task.
   Detection rows plot ``test_mAP@0.5``; segmentation rows plot the
   same cross-task axis (segmentation → intervals → mAP@0.5). Adapted
   from P0's ``generate_scaling_grid`` with ``x_col="size_mb"``.

3. ``real_time_factor.pdf``
   Horizontal bar chart of the real-time speedup factor
   ``ρ = N_point / (τ · f_s)`` per model, where N_point is the
   per-window sample count, τ is inference latency and f_s the
   acquisition sampling rate. ρ > 1 means the inference bus runs
   faster than the signal arrives (real-time, margin = ρ − 1);
   ρ < 1 means it saturates and the input queue grows unbounded.
   For N multiplexed buses on the same core, the stability
   condition is ``Σ 1/ρ_i < 1``. Linear x-axis with a dashed
   threshold at ρ = 1 and a shaded saturated zone makes the
   deployable-vs-saturated split visually obvious. ``N_point``
   and ``f_s`` are read from ``dataset.yaml``
   (``signal_lengths.particles`` and ``sampling_frequency_hz``);
   ``--signal-duration-ms`` overrides their ratio.

4. ``accuracy_vs_length.pdf``
   Cross-task accuracy (mAP@0.5) vs input length, one curve per model.
   Requires runs with heterogeneous ``input_length``; if the runs
   directory contains a single length the figure still renders and
   annotates the constant length so the user knows a length sweep is
   needed.

Usage
-----
    python -m detseg.plotting
    python -m detseg.plotting \\
        --detection-dir artifacts/SMI_Detection_CNN_transformers/detection/detseg_output \\
        --segmentation-dir artifacts/SMI_Detection_CNN_transformers/segmentation/detseg_output_seg \\
        --dataset-yaml datasets/processed/yolo-v3/v1/dataset.yaml \\
        --out-dir artifacts/SMI_Detection_CNN_transformers/combined/detseg_output_combined/figures
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import defaultdict
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from detseg.models.families import (
    FAMILY_COLORS,
    FAMILY_HATCHES,
    FAMILY_ORDER,
    family_of,
)

# ──────────────────────────────────────────────────────────────────────
# Publication style — ported from P0/pub_utils.py so P1 stays standalone
# ──────────────────────────────────────────────────────────────────────
COL_W = 3.39
DCOL_W = 7.00
FIG_SINGLE = (COL_W, 2.10)
FIG_SINGLE_TALL = (COL_W, 3.22)
FIG_DOUBLE = (DCOL_W, 2.70)

PUB_RC = {
    "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "grid.linewidth": 0.4,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0,
}


def apply_publication_style() -> None:
    plt.rcParams.update(PUB_RC)


# Okabe-Ito palette keyed by P1 backbone / segmenter name. Detection
# backbones reuse the P0 family color when the analogue is clear
# (inception1d ↔ InceptionTime1D, resnet1d ↔ ResNet1D); segmentation
# models pick up the remaining CVD-safe hues.
MODEL_COLORS = {
    # Detection backbones / transformer segmenters. swin1d holds the reddish-purple "rose" slot
    # so it lines up with FAMILY_COLORS["Transformer"] and stays pink
    # whether a figure encodes per-model or per-family.
    "fcn1d":           "#0072B2",  # blue (OI)
    "resnet1d":        "#D55E00",  # vermillion (OI)
    "inception1d":     "#AA4499",  # purple (Tol)
    "tcn1d":           "#E69F00",  # orange (OI)
    "conv1d_gap":      "#F0E442",  # yellow (OI)
    "swin1d":          "#CC79A7",  # reddish purple (OI) — Transformer
    "convnext1d":      "#44AA99",  # teal (Tol) — CNN-modern family
    "patchtst":        "#332288",  # indigo (Tol) — Transformer, distinct from swin1d
    "patchtst_compact": "#6699CC",
    "patchtst_pretrained": "#117733",  # green (Tol) — pretrained transformer
    "patchtst_pretrained_frozen": "#88CCEE",
    "patchtst_pretrained_full": "#117733",
    "moment_official": "#AA4499",
    "moment_official_frozen": "#AA4499",
    "moment_official_full": "#882255",
    # Segmentation models
    "phasenet":        "#009E73",  # bluish green (OI)
    "ecg_delnet":      "#56B4E9",  # sky blue (OI)
    "ed_tcn":          "#E6AB02",  # dark yellow (OI)
    "ms_tcn":          "#882255",  # wine (Tol)
}
_DEFAULT_COLOR = "#333333"

MODEL_MARKERS = {
    "fcn1d":           "o",
    "resnet1d":        "X",
    "inception1d":     "D",
    "tcn1d":           "v",
    "conv1d_gap":      "*",
    "swin1d":          "h",
    "convnext1d":      "<",
    "patchtst":        ">",
    "patchtst_compact": "D",
    "patchtst_pretrained": "8",
    "patchtst_pretrained_frozen": "8",
    "patchtst_pretrained_full": "<",
    "moment_official": "P",
    "moment_official_frozen": "P",
    "moment_official_full": "X",
    "phasenet":        "^",
    "ecg_delnet":      "P",
    "ed_tcn":          "s",
    "ms_tcn":          "p",
}
_DEFAULT_MARKER = "o"

MODEL_LINESTYLES = {
    "fcn1d":           "-",
    "resnet1d":        (0, (1, 1, 1, 1, 5, 1)),
    "inception1d":     ":",
    "tcn1d":           (0, (3, 1, 1, 1)),
    "conv1d_gap":      (0, (1, 2)),
    "swin1d":          (0, (5, 1, 1, 1, 1, 1)),
    "convnext1d":      (0, (4, 1, 2, 1)),
    "patchtst":        (0, (2, 1, 1, 1, 1, 1)),
    "patchtst_compact": ":",
    "patchtst_pretrained": "--",
    "patchtst_pretrained_frozen": "--",
    "patchtst_pretrained_full": "-",
    "moment_official": "--",
    "moment_official_frozen": "--",
    "moment_official_full": "-",
    "phasenet":        "-.",
    "ecg_delnet":      (0, (5, 2)),
    "ed_tcn":          "--",
    "ms_tcn":          (0, (3, 2, 1, 2)),
}
_DEFAULT_LINESTYLE = "-"

TASK_COLORS = {"detection": "#D55E00", "segmentation": "#009E73"}

# Kernel-launch floor for the RTX A1000 — same value used in P0 so the
# two benchmarks' latency figures line up on a shared x-axis scale.
KERNEL_LAUNCH_FLOOR_MS = 0.14


def _color(model: str) -> str:
    return MODEL_COLORS.get(model, _DEFAULT_COLOR)


def _marker(model: str) -> str:
    return MODEL_MARKERS.get(model, _DEFAULT_MARKER)


def _linestyle(model: str):
    return MODEL_LINESTYLES.get(model, _DEFAULT_LINESTYLE)


def _remove_chartjunk(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _emit_pdf(fig, figures_dir: pathlib.Path, fname: str) -> None:
    """Save a vector PDF and close the figure (no PNG sibling)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / fname
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ──────────────────────────────────────────────────────────────────────
# Aggregation helpers — used by every figure that needs mean ± std over
# seeds. Keeping the filtering knobs (``head``, ``param_budget``,
# ``task``) here means each generator can narrow the records without
# duplicating boilerplate.
# ──────────────────────────────────────────────────────────────────────
def _pick(rec: dict, *keys, default=None):
    """Return the first key present in rec with a non-None value."""
    for k in keys:
        v = rec.get(k)
        if v is not None:
            return v
    return default


def _filter_records(
    records: list[dict],
    *,
    head: str | None = None,
    param_budget: int | None = None,
    task: str | None = None,
    models: Iterable[str] | None = None,
) -> list[dict]:
    """Return the subset of records matching the filter kwargs.

    ``head``          : exact match on detection ``rec['head']`` (or fall back
                        to ``yolo`` for legacy records). Segmentation rows are
                        not head-filtered.
    ``param_budget``  : exact match on ``rec['param_budget']``.
    ``task``          : exact match on ``rec['task']``.
    ``models``        : iterable of allowed ``rec['model']`` values; any
                        record whose ``model`` is not in the set is
                        dropped. Used to scope figures to a specific
                        sub-zoo (e.g. the 4-backbone CNN-vs-Transformer
                        comparison) without removing JSONs from disk.
    Any kwarg left as ``None`` is ignored (no filter on that field).
    """
    allowed = set(models) if models is not None else None
    out = []
    for r in records:
        if task is not None and r.get("task") != task:
            continue
        if head is not None and r.get("task") == "detection":
            rh = _pick(r, "head", default="yolo")
            if rh != head:
                continue
        if param_budget is not None:
            if r.get("param_budget") != param_budget:
                continue
        if allowed is not None and r.get("model") not in allowed:
            continue
        out.append(r)
    return out


def _aggregate_by_model(
    records: list[dict],
    *,
    head: str | None = None,
    param_budget: int | None = None,
    task: str | None = None,
    metrics: Iterable[str] = ("test_mAP@0.5", "test_mAP@0.3", "test_mAP@0.7"),
) -> dict[str, dict]:
    """Aggregate across seeds per model and return per-metric summaries.

    Output shape::

        {model_name: {
            "family":  "CNN" | "CNN-modern" | "Transformer",
            "n_seeds": int,
            "metrics": {
                metric_key: {"mean": float, "std": float,
                             "min":  float, "max": float,
                             "count": int,
                             "values": list[float]},
                ...
            }
        }, ...}

    Missing metrics (``None`` or ``NaN``) are filtered out of the list
    before aggregation; if that leaves 0 valid values, the summary for
    that metric is ``None``.
    """
    from detseg.models.families import family_of

    selected = _filter_records(
        records, head=head, param_budget=param_budget, task=task,
    )
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in selected:
        by_model[r["model"]].append(r)

    out: dict[str, dict] = {}
    for model, recs in by_model.items():
        per_metric: dict[str, dict | None] = {}
        for key in metrics:
            vals = [r.get(key) for r in recs]
            vals = [float(v) for v in vals if v is not None and v == v]  # drop NaN/None
            if not vals:
                per_metric[key] = None
                continue
            arr = np.asarray(vals, dtype=np.float64)
            per_metric[key] = {
                "mean":  float(arr.mean()),
                "std":   float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "min":   float(arr.min()),
                "max":   float(arr.max()),
                "count": int(arr.size),
                "values": vals,
            }
        out[model] = {
            "family":  family_of(model),
            "n_seeds": len(recs),
            "metrics": per_metric,
        }
    return out


# ──────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────
def _load_runs(
    detection_dir: pathlib.Path | None,
    segmentation_dir: pathlib.Path | None,
) -> list[dict]:
    """Read every ``runs/*.json`` under the two output directories.

    Returns a unified list of records keyed by ``task`` and ``model``.
    Segmentation JSONs store the model name under ``model``; detection
    JSONs under ``backbone``. Normalise both to ``model``.
    """
    records: list[dict] = []
    for task, base in (("detection", detection_dir),
                       ("segmentation", segmentation_dir)):
        if base is None:
            continue
        runs = base / "runs"
        if not runs.exists():
            print(f"  [warn] {runs} does not exist — skipping {task}")
            continue
        for jf in sorted(runs.glob("*.json")):
            with open(jf) as f:
                rec = json.load(f)
            rec.setdefault("task", task)
            if "model" not in rec and "backbone" in rec:
                rec["model"] = rec["backbone"]
            # test_mAP@0.5 is the cross-task axis. Segmentation runs
            # emit it via mask_to_intervals + compute_map1d upstream.
            rec["_map50"] = rec.get("test_mAP@0.5")
            rec["_latency_ms"] = rec.get("latency_median_ms")
            rec["_size_mb"] = rec.get("size_mb")
            rec["_input_length"] = rec.get("input_length")
            records.append(rec)
    print(f"Loaded {len(records)} run records")
    return records


def _load_signal_duration(dataset_yaml: pathlib.Path | None) -> float | None:
    """Return signal duration in ms, read from a YOLO ``dataset.yaml``.

    The YAML carries ``signal_lengths.particles`` (samples) and
    ``sampling_frequency_hz``; their ratio is the per-window duration
    used to compute the real-time factor.
    """
    if dataset_yaml is None or not dataset_yaml.exists():
        return None
    try:
        import yaml  # type: ignore
    except ImportError:
        print("  [warn] PyYAML not installed — cannot read dataset.yaml")
        return None
    with open(dataset_yaml) as f:
        cfg = yaml.safe_load(f)
    sig = cfg.get("signal_lengths") or {}
    length = sig.get("particles") or sig.get("noise")
    fs = cfg.get("sampling_frequency_hz")
    if length is None or fs is None:
        return None
    return float(length) / float(fs) * 1000.0  # → ms


# ──────────────────────────────────────────────────────────────────────
# 1. Error-rate vs median latency (adapted from P0's pareto_latency_focus)
# ──────────────────────────────────────────────────────────────────────
def _pareto_front(xs, ys) -> list[int]:
    """Indices of points on the Pareto front (min x, max y)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    front: list[int] = []
    best = -float("inf")
    for i in order:
        if ys[i] > best:
            front.append(i)
            best = ys[i]
    return front


def generate_error_rate_vs_latency(
    records: list[dict], out_dir: pathlib.Path,
    *,
    head: str | None = "fcos",
) -> None:
    """Pareto error-rate vs latency on a single head (default fcos).

    With a multi-head zoo (yolo/fcos/detr) mixing them on the same plot
    confounds the architectural story; we filter to the publication-
    grade head by default. Per-backbone, latency and accuracy are
    averaged across seeds before the Pareto computation so each
    architecture appears at most once on the front.
    """
    apply_publication_style()
    raw = [r for r in _filter_records(records, head=head, task="detection")
           if r.get("_latency_ms") is not None
           and r.get("_map50") is not None]
    if not raw:
        print(f"  [error_rate_latency] no runs with both latency and mAP@0.5 for head={head}")
        return

    # Aggregate seeds per (model, task) so the Pareto front sees one
    # point per architecture, not one per (architecture, seed).
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in raw:
        grouped[(r["task"], r["model"])].append(r)
    rows: list[dict] = []
    for (task, model), recs in grouped.items():
        rows.append({
            "task": task,
            "model": model,
            "_latency_ms": float(np.mean([r["_latency_ms"] for r in recs])),
            "_map50": float(np.mean([r["_map50"] for r in recs])),
            "_map50_std": float(np.std([r["_map50"] for r in recs], ddof=1))
            if len(recs) > 1 else 0.0,
        })

    latency = np.array([r["_latency_ms"] for r in rows])
    acc = np.array([r["_map50"] for r in rows])
    err = 1.0 - acc
    models = [r["model"] for r in rows]
    tasks = [r["task"] for r in rows]

    # Clip the y-window so outliers don't flatten the interesting band.
    err_lo = max(1e-3, err[err > 0].min() * 0.85) if np.any(err > 0) else 1e-3
    err_hi = min(1.0, max(err.max() * 1.05, 0.5))

    fig, ax = plt.subplots(figsize=(DCOL_W, 3.6))

    # Kernel-launch floor band — sub-floor latency is dominated by CUDA
    # launch overhead, not model compute.
    ax.axvspan(0, KERNEL_LAUNCH_FLOOR_MS, color="0.85", alpha=0.45, zorder=0)
    ax.text(
        KERNEL_LAUNCH_FLOOR_MS * 0.96, err_lo * 1.25,
        "kernel-launch\nfloor",
        ha="right", va="bottom", fontsize=7, color="0.30", style="italic",
    )

    # Scatter — color+marker per model, edge color per task so the task
    # identity is readable without a second legend.
    seen = set()
    for lat, e, m, t in zip(latency, err, models, tasks):
        c = _color(m)
        mk = _marker(m)
        label = m if m not in seen else None
        seen.add(m)
        ax.scatter(
            lat, e, s=42, color=c, marker=mk,
            edgecolor=TASK_COLORS.get(t, "black"), linewidth=0.8,
            label=label, zorder=3,
        )

    # Pareto front on the full data (log-latency vs error).
    idx = _pareto_front(latency, acc)
    pf_lat = latency[idx]
    pf_err = err[idx]
    pf_models = [models[i] for i in idx]
    order = np.argsort(pf_lat)
    pf_lat = pf_lat[order]
    pf_err = pf_err[order]
    pf_models = [pf_models[i] for i in order]

    ax.plot(
        pf_lat, pf_err,
        color="black", linestyle="--", linewidth=1.4, alpha=0.9, zorder=4,
    )
    ax.scatter(
        pf_lat, pf_err,
        facecolor="none", edgecolor="black", linewidth=0.8, s=60, zorder=5,
    )

    badge_bbox = dict(boxstyle="round,pad=0.15", facecolor="white",
                      edgecolor="none", alpha=0.85)
    _offsets = [(7, 7), (7, -10), (-14, 7), (-14, -10)]
    for i, (lat, e) in enumerate(zip(pf_lat, pf_err)):
        dx, dy = _offsets[i % len(_offsets)]
        ax.annotate(
            str(i + 1), xy=(lat, e),
            xytext=(dx, dy), textcoords="offset points",
            ha="left" if dx > 0 else "right",
            va="bottom" if dy > 0 else "top",
            fontsize=8, fontweight="bold", bbox=badge_bbox, zorder=6,
        )

    # Iso-accuracy horizontal guides.
    for a in (0.5, 0.7, 0.8, 0.9, 0.95):
        e = 1.0 - a
        if err_lo <= e <= err_hi:
            ax.axhline(e, color="0.55", linestyle=":", linewidth=0.5, zorder=1)
            ax.text(
                1.005, e, f"  {a:.2f}",
                transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=7, color="0.30",
            )

    # Side-key table with the Pareto-optimal models.
    key_lines = [
        f"{'#':<2s}{'Model':<13s}{'Lat (ms)':>10s}{'mAP@0.5':>10s}",
        "─" * 37,
    ]
    for i, (lat, e, m) in enumerate(zip(pf_lat, pf_err, pf_models)):
        key_lines.append(
            f"{i + 1:<2d}{m:<13s}{lat:>10.2f}{1 - e:>10.3f}"
        )
    ax.text(
        0.985, 0.035, "\n".join(key_lines),
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7, family="monospace", linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor="0.4", linewidth=0.5, alpha=0.85),
        zorder=7,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(latency.min() * 0.85, latency.max() * 1.15)
    ax.set_ylim(err_lo, err_hi)

    def _fmt(v, _):
        if v >= 0.1:
            return f"{v:.1f}"
        if v >= 0.01:
            return f"{v:.2f}"
        return f"{v:.3f}"

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_locator(
        mticker.LogLocator(base=10.0, subs=(1.0, 2.0, 3.0, 5.0), numticks=12)
    )
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(True, which="major", alpha=0.30, linewidth=0.4)
    ax.grid(True, which="minor", alpha=0.12, linewidth=0.3)
    ax.set_xlabel("Median inference latency (ms)  —  batch = 1")
    ax.set_ylabel(r"Error rate  $(1 - \mathrm{mAP}@0.5)$   [log]")
    _remove_chartjunk(ax)

    ax.legend(
        loc="upper right", ncol=2, columnspacing=0.7, handletextpad=0.35,
        borderaxespad=0.5, fontsize=7, frameon=True, framealpha=0.85,
    )

    fig.subplots_adjust(left=0.085, right=0.93, top=0.97, bottom=0.13)
    _emit_pdf(fig, out_dir, "error_rate_latency.pdf")


# ──────────────────────────────────────────────────────────────────────
# 2. Accuracy-size grid (adapted from P0's generate_scaling_grid)
# ──────────────────────────────────────────────────────────────────────
def _grid_layout(n_panels: int) -> tuple[int, int, tuple[float, float]]:
    if n_panels <= 3:
        n_cols = n_panels
    elif n_panels <= 8:
        n_cols = math.ceil(n_panels / 2)
    else:
        n_cols = max(1, math.ceil(math.sqrt(n_panels)))
    n_rows = max(1, (n_panels + n_cols - 1) // n_cols)
    row_h = (DCOL_W * 0.50) / 2
    return n_rows, n_cols, (DCOL_W, row_h * n_rows)


def generate_accuracy_size_grid(
    records: list[dict], out_dir: pathlib.Path,
    *,
    head: str | None = "fcos",
) -> None:
    apply_publication_style()
    rows = [r for r in _filter_records(records, head=head)
            if r.get("_size_mb") is not None
            and r.get("_map50") is not None]
    if not rows:
        print(f"  [accuracy_size_grid] no runs with both size_mb and mAP@0.5 for head={head}")
        return

    # Aggregate across seeds: mean + std per (task, model).
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["task"], r["model"])].append(r)

    # One panel per task so detection and segmentation cluster separately.
    tasks = sorted({r["task"] for r in rows})
    n_rows, n_cols, figsize = _grid_layout(len(tasks))
    legend_h = 0.55
    fig_w, fig_h = figsize
    figsize = (fig_w, fig_h + legend_h)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=figsize, sharey=True, squeeze=False,
    )

    all_sizes = np.array([r["_size_mb"] for r in rows])
    all_acc = np.array([r["_map50"] for r in rows])
    xmin = max(1e-2, all_sizes.min() * 0.5)
    xmax = all_sizes.max() * 2.0
    ymin = max(0.0, all_acc.min() - 0.05)
    ymax = min(1.0, all_acc.max() + 0.05)

    used_models: list[str] = []
    for ax, task in zip(axes.flat, tasks):
        for (t, m), runs in sorted(grouped.items()):
            if t != task:
                continue
            sizes = np.array([r["_size_mb"] for r in runs])
            accs = np.array([r["_map50"] for r in runs])
            order = np.argsort(sizes)
            sizes = sizes[order]
            accs = accs[order]
            color = _color(m)
            marker = _marker(m)
            ls = _linestyle(m)
            ax.plot(
                sizes, accs, color=color, marker=marker, linestyle=ls,
                markersize=5, linewidth=1.2,
                markeredgecolor="white", markeredgewidth=0.3,
                label=m,
            )
            if m not in used_models:
                used_models.append(m)

        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, alpha=0.3, linewidth=0.4)
        ax.set_axisbelow(True)
        _remove_chartjunk(ax)
        ax.tick_params(labelsize=7)
        ax.text(
            0.03, 0.96, task, transform=ax.transAxes,
            ha="left", va="top", fontsize=8, fontweight="bold",
            color=TASK_COLORS.get(task, "black"),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="0.7", alpha=0.85),
        )

    # Hide unused axes.
    for ax in axes.flat[len(tasks):]:
        ax.set_visible(False)

    # Shared legend across all models appearing in the figure.
    from matplotlib.lines import Line2D
    handles = [
        Line2D(
            [0], [0], color=_color(m), marker=_marker(m),
            linestyle=_linestyle(m), linewidth=1.0, markersize=4.0,
            markeredgecolor="white", markeredgewidth=0.3, label=m,
        )
        for m in used_models
    ]

    legend_frac = legend_h / figsize[1]
    # Push the shared x-label above the legend strip, and keep enough
    # bottom margin so it never slides into the 10^x xticks.
    fig.supxlabel("Model size (MB)", fontsize=8, y=legend_frac + 0.11)
    fig.supylabel("test mAP@0.5", fontsize=8, x=0.02)
    # Legend with up to 4 cols so a zoo of 7-8 backbones fits on 2 rows.
    ncol = min(len(handles), 4)
    n_leg_rows = math.ceil(len(handles) / ncol)
    fig.subplots_adjust(
        left=0.10, right=0.99,
        top=1.0 - (0.06 * fig_h / figsize[1]),
        bottom=legend_frac + 0.22,
        wspace=0.12, hspace=0.40,
    )
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
        ncol=ncol, columnspacing=1.2,
        handletextpad=0.4, handlelength=2.2,
        frameon=False, fontsize=7,
    )
    _emit_pdf(fig, out_dir, "accuracy_size_grid.pdf")


# ──────────────────────────────────────────────────────────────────────
# accuracy_macs_grid — same idea but X = MACs (which varies even when
# --param-budget makes parameter counts uniform).
# ──────────────────────────────────────────────────────────────────────
def generate_accuracy_macs_grid(
    records: list[dict], out_dir: pathlib.Path,
    *,
    head: str | None = "fcos",
) -> None:
    """Same layout as accuracy_size_grid but plotted against MACs.

    With ``--param-budget`` enforced, every backbone lands at the same
    state-dict size, so the size-grid collapses into vertical clusters.
    MACs (forward-pass cost) does still vary across architectures
    (depthwise vs dense, attention vs convolution) and is a more
    informative deployability axis.
    """
    apply_publication_style()
    rows = []
    for r in _filter_records(records, head=head):
        macs = r.get("macs") or r.get("model_macs")
        acc = r.get("_map50")
        if macs is None or acc is None:
            continue
        r2 = dict(r)
        r2["_macs"] = float(macs)
        rows.append(r2)
    if not rows:
        print(f"  [accuracy_macs_grid] no runs with (macs, mAP@0.5) for head={head}")
        return

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["task"], r["model"])].append(r)

    tasks = sorted({r["task"] for r in rows})
    n_rows, n_cols, figsize = _grid_layout(len(tasks))
    legend_h = 0.55
    fig_w, fig_h = figsize
    figsize = (fig_w, fig_h + legend_h)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=figsize, sharey=True, squeeze=False,
    )

    all_macs = np.array([r["_macs"] for r in rows])
    all_acc = np.array([r["_map50"] for r in rows])
    xmin = max(1.0, all_macs.min() * 0.7)
    xmax = all_macs.max() * 1.5
    ymin = max(0.0, all_acc.min() - 0.05)
    ymax = min(1.0, all_acc.max() + 0.05)

    used_models: list[str] = []
    for ax, task in zip(axes.flat, tasks):
        for (t, m), runs in sorted(grouped.items()):
            if t != task:
                continue
            macs = np.array([r["_macs"] for r in runs])
            accs = np.array([r["_map50"] for r in runs])
            # Mean per backbone (one point with error bars across seeds).
            mean_macs = float(np.mean(macs))
            mean_acc = float(np.mean(accs))
            std_acc = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
            color = _color(m)
            marker = _marker(m)
            ax.errorbar(
                [mean_macs], [mean_acc], yerr=[std_acc] if std_acc > 0 else None,
                color=color, marker=marker, markersize=7,
                markeredgecolor="white", markeredgewidth=0.4,
                linestyle="none", elinewidth=0.7, capsize=2.5,
                label=m, zorder=3,
            )
            if m not in used_models:
                used_models.append(m)

        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, alpha=0.3, linewidth=0.4)
        ax.set_axisbelow(True)
        _remove_chartjunk(ax)
        ax.tick_params(labelsize=7)
        ax.text(
            0.03, 0.96, task, transform=ax.transAxes,
            ha="left", va="top", fontsize=8, fontweight="bold",
            color=TASK_COLORS.get(task, "black"),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="0.7", alpha=0.85),
        )

    for ax in axes.flat[len(tasks):]:
        ax.set_visible(False)

    from matplotlib.lines import Line2D
    handles = [
        Line2D(
            [0], [0], color=_color(m), marker=_marker(m),
            linestyle="none", markersize=5.0,
            markeredgecolor="white", markeredgewidth=0.4, label=m,
        )
        for m in used_models
    ]

    legend_frac = legend_h / figsize[1]
    fig.supxlabel("MACs per forward pass  [log]", fontsize=8, y=legend_frac + 0.11)
    fig.supylabel(r"test $\mathrm{mAP}@0.5$  (mean over seeds)", fontsize=8, x=0.02)
    ncol = min(len(handles), 4)
    fig.subplots_adjust(
        left=0.10, right=0.99,
        top=1.0 - (0.06 * fig_h / figsize[1]),
        bottom=legend_frac + 0.22,
        wspace=0.12, hspace=0.40,
    )
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
        ncol=ncol, columnspacing=1.2,
        handletextpad=0.4, handlelength=1.2,
        frameon=False, fontsize=7,
    )
    _emit_pdf(fig, out_dir, "accuracy_macs_grid.pdf")


# ──────────────────────────────────────────────────────────────────────
# 3. Real-time factor bar chart
# ──────────────────────────────────────────────────────────────────────
def generate_real_time_factor(
    records: list[dict],
    out_dir: pathlib.Path,
    signal_duration_ms: float | None,
    *,
    n_points: float | None = None,
    fs_hz: float | None = None,
    head: str | None = "fcos",
    models: Iterable[str] | None = None,
) -> None:
    apply_publication_style()
    if signal_duration_ms is None or signal_duration_ms <= 0:
        print("  [real_time_factor] missing signal duration — pass "
              "--dataset-yaml or --signal-duration-ms")
        return

    # Aggregate latency across seeds (mean) per (task, model). Filter
    # by head so yolo (light) and detr (heavy) measurements aren't mixed.
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in _filter_records(records, head=head, models=models):
        lat = r.get("_latency_ms")
        if lat is None:
            continue
        grouped[(r["task"], r["model"])].append(lat)
    if not grouped:
        print(f"  [real_time_factor] no runs with latency_median_ms for head={head}")
        return

    entries = [
        (task, model, float(np.mean(lats)),
         float(np.std(lats)) if len(lats) > 1 else 0.0)
        for (task, model), lats in grouped.items()
    ]
    # Ascending latency = descending ρ, and y=0 is at the bottom (no
    # invert), so the best (highest ρ, longest bar) sits at the bottom
    # — matches P0's pareto_latency.pdf "down = better" reading.
    entries.sort(key=lambda e: e[2])

    labels = [f"{m}" for _, m, *_ in entries]
    # ρ = N_point / (τ · f_s) = (N_point / f_s) / τ = signal_duration_ms / latency_ms
    rho = np.array([signal_duration_ms / lat for _, _, lat, _ in entries])
    # Propagated error: |δρ/ρ| = |δτ/τ| (since ρ ∝ 1/τ) → δρ = ρ · δτ/τ.
    rho_err = np.array([
        rho[i] * (entries[i][3] / entries[i][2]) if entries[i][3] > 0 else 0.0
        for i in range(len(entries))
    ])
    families = [family_of(m) for _, m, *_ in entries]
    colors = [_color(m) for _, m, *_ in entries]
    hatches = [FAMILY_HATCHES[f] for f in families]

    fig_h = max(2.4, 0.32 * len(entries) + 1.0)
    fig, ax = plt.subplots(figsize=(COL_W * 1.6, fig_h))
    y_pos = np.arange(len(entries))
    bars = ax.barh(
        y_pos, rho, xerr=rho_err if rho_err.any() else None,
        color=colors, edgecolor="white", linewidth=0.6,
        error_kw=dict(ecolor="0.3", elinewidth=0.6, capsize=2),
        zorder=3,
    )
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    # Shade the saturated zone (ρ < 1) so the deployability split is
    # immediately visible against the linear x-axis. Dashed threshold
    # line on top of the shading anchors the cutoff.
    ax.axvspan(0, 1.0, alpha=0.10, color="0.45", zorder=1)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=0.8, zorder=4)
    ax.text(
        1.0, 1.02, r"$\rho = 1$",
        transform=ax.get_xaxis_transform(),
        fontsize=7, color="0.25", va="bottom", ha="center", style="italic",
    )

    # Numeric annotation to the right of each bar. Offset is a small
    # constant in data units so it scales with the linear axis.
    x_pad = max(rho.max() * 0.012, 0.05)
    for yi, v in zip(y_pos, rho):
        ax.text(
            v + x_pad, yi, f"{v:.2f}",
            va="center", ha="left", fontsize=7, color="0.15",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    # Linear x-axis (no log): keeps the ρ = 1 deployability threshold
    # visually crisp — log scale collapses it to log(1) = 0 and erases
    # the demarcation between deployable and saturated models.
    ax.set_xlim(0, max(rho.max() * 1.18, 2.0))

    if n_points is not None and fs_hz is not None:
        fs_label = (rf"{fs_hz / 1e6:.1f}$ MHz"
                    if fs_hz >= 1e6 else rf"{fs_hz / 1e3:.1f}$ kHz")
        ax.set_xlabel(
            rf"$\rho = N_\mathrm{{point}} / (\tau \cdot f_s)$"
            rf"   ($N_\mathrm{{point}} = {int(n_points)}$, "
            rf"$f_s = {fs_label})"
        )
    else:
        ax.set_xlabel(
            rf"$\rho = N_\mathrm{{point}} / (\tau \cdot f_s)$"
            rf"   ($N_\mathrm{{point}}/f_s = {signal_duration_ms:.2f}$ ms)"
        )
    ax.grid(True, axis="x", which="both", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)
    _remove_chartjunk(ax)

    # No legend: bars are labelled on the y-axis (one per model) and
    # the per-model colour now matches MODEL_COLORS so identity is
    # already redundant. Hatches still group families visually.

    # Device annotation — RTF only makes sense relative to the deployment
    # target. Latency is measured on CPU (single-thread, batch=1) as the
    # closest available proxy for embedded inference.
    ax.text(
        0.99, 0.02, "CPU torch, batch=1",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6, color="0.35", style="italic",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                  edgecolor="0.7", alpha=0.85),
    )

    fig.subplots_adjust(left=0.22, right=0.97, top=0.92, bottom=0.16)
    _emit_pdf(fig, out_dir, "real_time_factor.pdf")


# ──────────────────────────────────────────────────────────────────────
# 4. Accuracy vs input length (adapted from P0/scripts/plot_acc_length.py)
# ──────────────────────────────────────────────────────────────────────
def generate_accuracy_vs_length(
    records: list[dict],
    out_dir: pathlib.Path,
    default_input_length: int | None,
    *,
    head: str | None = "fcos",
    models: Iterable[str] | None = None,
) -> None:
    apply_publication_style()
    # Fall back to a provided default when JSONs omit input_length.
    rows: list[tuple[str, str, int, float]] = []
    for r in _filter_records(records, head=head, models=models):
        L = r.get("_input_length") or default_input_length
        acc = r.get("_map50")
        if L is None or acc is None:
            continue
        rows.append((r["task"], r["model"], int(L), float(acc)))

    if not rows:
        print("  [accuracy_vs_length] no runs with (input_length, mAP@0.5)")
        return

    grouped: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for t, m, L, acc in rows:
        grouped[(t, m)].append((L, acc))

    lengths = sorted({L for _, _, L, _ in rows})
    single_length = len(lengths) == 1

    fig, ax = plt.subplots(figsize=FIG_DOUBLE)
    for (task, model), pts in sorted(grouped.items()):
        pts.sort()
        xs = [p[0] for p in pts]
        # Mean per length when seeds landed on the same length.
        ys_by_L: dict[int, list[float]] = defaultdict(list)
        for L, a in pts:
            ys_by_L[L].append(a)
        xs_unique = sorted(ys_by_L)
        ys_unique = [float(np.mean(ys_by_L[L])) for L in xs_unique]
        ax.plot(
            xs_unique, ys_unique,
            color=_color(model), marker=_marker(model),
            linestyle=_linestyle(model), linewidth=1.2, markersize=5,
            markeredgecolor="white", markeredgewidth=0.3,
            label=f"{model} ({task[:3]})",
        )

    ax.set_xlabel("Input length (samples)")
    ax.set_ylabel("test mAP@0.5")
    if not single_length:
        ax.set_xscale("log", base=2)
        ax.set_xticks(lengths)
        ax.set_xticklabels([str(L) for L in lengths])
    else:
        L = lengths[0]
        ax.set_xticks([L])
        ax.set_xticklabels([str(L)])
        ax.text(
            0.98, 0.02,
            "length sweep not available — rerun training\n"
            "with different --input-length to populate this plot",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="0.30", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="0.7", alpha=0.85),
        )
    ax.grid(True, alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)
    _remove_chartjunk(ax)
    # Figure-level legend so it stays below the axis x-label no matter
    # how many rows of entries it needs.
    ncol = min(4, len(grouped))
    n_rows = math.ceil(len(grouped) / ncol)
    legend_h_in = 0.22 * n_rows
    fig_h_in = fig.get_size_inches()[1]
    bottom_margin = (legend_h_in + 0.55) / fig_h_in
    fig.subplots_adjust(
        left=0.08, right=0.98, top=0.96, bottom=bottom_margin,
    )
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=ncol, frameon=False, fontsize=7,
        handletextpad=0.4, columnspacing=0.9,
    )
    _emit_pdf(fig, out_dir, "accuracy_vs_length.pdf")


# ──────────────────────────────────────────────────────────────────────
# F12 — Seed variance headline (Q5: methodological soundness)
# Directive: "Report variance across seeds […] with error bars on the
# headline table. A 0.5 mAP gap that's within seed variance is not a result."
# ──────────────────────────────────────────────────────────────────────
def generate_seed_variance_headline(
    records: list[dict],
    out_dir: pathlib.Path,
    *,
    head: str | None = None,
    param_budget: int | None = None,
    metric: str = "test_mAP@0.5",
) -> None:
    apply_publication_style()
    agg = _aggregate_by_model(
        records, task="detection",
        head=head, param_budget=param_budget,
        metrics=(metric,),
    )
    rows = [
        (m, info["family"], info["metrics"][metric])
        for m, info in agg.items()
        if info["metrics"].get(metric) is not None
    ]
    if not rows:
        print(f"  [seed_variance] no records for head={head} metric={metric}")
        return

    # Order strictly by descending mean — this is the "headline" plot,
    # readers want to see the ranking by accuracy at a glance. Family
    # is conveyed via colour + hatch so the architectural lens is still
    # visible without forcing a family-wise grouping that hides the
    # actual ranking.
    rows.sort(key=lambda r: -r[2]["mean"])

    n = len(rows)
    fig_h = max(COL_W, 0.32 * n + 1.1)
    fig, ax = plt.subplots(figsize=(COL_W * 1.6, fig_h))
    y_pos = np.arange(n)

    means = np.array([r[2]["mean"] for r in rows])
    stds = np.array([r[2]["std"] for r in rows])
    colors = [_color(r[0]) for r in rows]
    hatches = [FAMILY_HATCHES[r[1]] for r in rows]

    bars = ax.barh(
        y_pos, means, xerr=stds if stds.any() else None,
        color=colors, edgecolor="white", linewidth=0.6,
        error_kw=dict(ecolor="0.25", elinewidth=0.7, capsize=2.5),
        zorder=3,
    )
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)

    for yi, m_val, sd in zip(y_pos, means, stds):
        ax.text(
            m_val + max(sd, 0.005) + 0.005, yi,
            f"{m_val:.3f} ± {sd:.3f}" if sd > 0 else f"{m_val:.3f}",
            va="center", ha="left", fontsize=7, color="0.15",
        )

    labels = [r[0] for r in rows]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    n_seeds_first = rows[0][2]["count"]
    seed_word = "seed" if n_seeds_first == 1 else "seeds"
    ax.set_xlabel(f"{metric}   (mean ± std over {n_seeds_first} {seed_word})")
    ax.set_xlim(0.0, min(1.0, max(means + stds) * 1.20 + 0.05))
    ax.grid(True, axis="x", which="major", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)
    _remove_chartjunk(ax)

    # No legend: bars are labelled on the y-axis (one per model) and
    # MODEL_COLORS already encodes identity. Hatches keep the family
    # cohort visible at a glance.
    fig.subplots_adjust(left=0.22, right=0.97, top=0.96, bottom=0.14)
    _emit_pdf(fig, out_dir, "seed_variance_headline.pdf")


# ──────────────────────────────────────────────────────────────────────
# F1 — Pareto mAP vs MACs (Q1: who wins the zoo)
# Directive: "Pareto plot of mAP vs MACs […] the most cited chart in
# comparison papers. Color by family (CNN vs Transformer vs hybrid)."
# ──────────────────────────────────────────────────────────────────────
def generate_pareto_map_vs_macs(
    records: list[dict],
    out_dir: pathlib.Path,
    *,
    head: str | None = "fcos",
    param_budget: int | None = None,
) -> None:
    """Pareto front of mAP@0.5 vs MACs. One point per (backbone, seed);
    Pareto computed on the (backbone-mean MACs, backbone-mean mAP@0.5)."""
    apply_publication_style()
    rows = []
    for r in _filter_records(records, head=head, param_budget=param_budget, task="detection"):
        macs = r.get("macs") or r.get("model_macs")
        acc = r.get("test_mAP@0.5")
        if macs is None or acc is None:
            continue
        rows.append((r["model"], family_of(r["model"]), float(macs), float(acc)))
    if not rows:
        print(f"  [pareto_macs] no records with (macs, mAP@0.5) for head={head}")
        return

    # Per-backbone mean (MACs should be identical across seeds; accuracy varies).
    by_model: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for m, _, macs, acc in rows:
        by_model[m].append((macs, acc))
    agg: list[tuple[str, str, float, float, float]] = []  # (model, fam, macs, acc_mean, acc_std)
    for m, pts in by_model.items():
        macs_mean = float(np.mean([p[0] for p in pts]))
        acc_vals = [p[1] for p in pts]
        acc_mean = float(np.mean(acc_vals))
        acc_std = float(np.std(acc_vals, ddof=1)) if len(acc_vals) > 1 else 0.0
        agg.append((m, family_of(m), macs_mean, acc_mean, acc_std))

    fig, ax = plt.subplots(figsize=(DCOL_W, 3.6))

    # Scatter — color and marker per backbone (stable across all 12 figures).
    for m, fam, macs, acc, sd in agg:
        ax.errorbar(
            macs, acc, yerr=sd if sd > 0 else None,
            color=_color(m), ecolor=_color(m),
            marker=_marker(m), markersize=8,
            markeredgecolor="white", markeredgewidth=0.5,
            linestyle="none", elinewidth=0.8, capsize=2.5,
            label=m, zorder=3,
        )

    # Pareto front on (min MACs, max mean accuracy).
    def _pareto(points: list[tuple[float, float]]) -> list[int]:
        order = sorted(range(len(points)), key=lambda i: points[i][0])
        front, best_y = [], -np.inf
        for i in order:
            if points[i][1] > best_y:
                front.append(i)
                best_y = points[i][1]
        return front

    pareto_pts = [(e[2], e[3]) for e in agg]
    idx = _pareto(pareto_pts)
    pf_sorted = sorted([(pareto_pts[i][0], pareto_pts[i][1], agg[i][0]) for i in idx])
    if pf_sorted:
        xs = [p[0] for p in pf_sorted]
        ys = [p[1] for p in pf_sorted]
        ax.plot(xs, ys, color="black", linestyle="--", linewidth=1.4, alpha=0.9, zorder=4)
        ax.scatter(xs, ys, facecolor="none", edgecolor="black",
                   linewidth=0.9, s=110, zorder=5)
        badge_bbox = dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.85)
        _offsets = [(8, 8), (8, -10), (-14, 8), (-14, -10)]
        for i, (x, y, _m) in enumerate(pf_sorted):
            dx, dy = _offsets[i % len(_offsets)]
            ax.annotate(
                str(i + 1), xy=(x, y),
                xytext=(dx, dy), textcoords="offset points",
                ha="left" if dx > 0 else "right",
                va="bottom" if dy > 0 else "top",
                fontsize=8, fontweight="bold", bbox=badge_bbox, zorder=6,
            )

        key_lines = [
            f"{'#':<2s}{'Model':<12s}{'MACs':>12s}{'mAP@0.5':>10s}",
            "─" * 36,
        ]
        for i, (x, y, m) in enumerate(pf_sorted):
            key_lines.append(f"{i + 1:<2d}{m:<12s}{x:>12.2e}{y:>10.3f}")
        ax.text(
            0.985, 0.035, "\n".join(key_lines),
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, family="monospace", linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="0.4", linewidth=0.5, alpha=0.85),
            zorder=7,
        )

    # Per-backbone legend (color + marker), placed *outside* the axes
    # on the right so it never occludes the Pareto badges or front.
    from matplotlib.lines import Line2D
    model_handles = [
        Line2D([0], [0], marker=_marker(m), color=_color(m),
               linestyle="none", markersize=6,
               markeredgecolor="white", markeredgewidth=0.5,
               label=m)
        for m, *_ in agg
    ]
    ax.legend(handles=model_handles, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0,
              fontsize=6.5, frameon=True, framealpha=0.9,
              ncol=1, title="Backbone", title_fontsize=7)

    ax.set_xscale("log")
    ax.set_xlabel("MACs per forward pass  [log]")
    ax.set_ylabel(r"test $\mathrm{mAP}@0.5$   (mean across seeds)")
    ax.set_ylim(0.0, min(1.0, max(e[3] + e[4] for e in agg) * 1.10 + 0.05))
    ax.grid(True, which="major", alpha=0.30, linewidth=0.4)
    ax.grid(True, which="minor", alpha=0.12, linewidth=0.3)
    _remove_chartjunk(ax)
    # Reserve right-side space for the external Backbone legend.
    fig.subplots_adjust(left=0.075, right=0.85, top=0.97, bottom=0.13)
    _emit_pdf(fig, out_dir, "pareto_map_vs_macs.pdf")


# ──────────────────────────────────────────────────────────────────────
# F4 — TIDE stacked bar (Q2: *why* a model wins)
# Directive: "TIDE-style stacked bar showing error decomposition for each
# model. Very high information density, reviewers love it."
# ──────────────────────────────────────────────────────────────────────
# Colours for the 5 prediction-side error types + TP. Uses a qualitative
# palette with enough contrast to read stacked, plus a greyed "missed" so
# false negatives don't compete with the prediction-side ink.
_TIDE_COLORS = {
    "TP":     "#117733",   # dark green (correct detection)
    "cls":    "#88CCEE",   # light cyan (Tol) — wrong class
    "loc":    "#E69F00",   # orange (bad localisation)
    "dup":    "#F0E442",   # yellow (duplicate)
    "bg":     "#882255",   # wine (background hallucination)
    "missed": "#999999",   # grey (FN — plotted on a parallel axis)
}
_TIDE_ORDER = ("TP", "cls", "loc", "dup", "bg")


def generate_tide_stacked_bar(
    records: list[dict],
    out_dir: pathlib.Path,
    *,
    head: str | None = "fcos",
    param_budget: int | None = None,
) -> None:
    apply_publication_style()
    # Aggregate counts across seeds per model (sum, then normalise).
    by_model: dict[str, dict] = {}
    for r in _filter_records(records, head=head, param_budget=param_budget, task="detection"):
        t = r.get("test_tide")
        if not t or "counts" not in t:
            continue
        counts = t["counts"]
        entry = by_model.setdefault(r["model"], {
            "fam": family_of(r["model"]),
            "sum": {k: 0 for k in (*_TIDE_ORDER, "missed")},
            "mAP": [],
            "n": 0,
        })
        for k in (*_TIDE_ORDER, "missed"):
            entry["sum"][k] += int(counts.get(k, 0))
        if r.get("test_mAP@0.5") is not None:
            entry["mAP"].append(float(r["test_mAP@0.5"]))
        entry["n"] += 1
    if not by_model:
        print("  [tide_stacked_bar] no runs with test_tide.counts")
        return

    # Order: by mAP@0.5 descending (best model leftmost).
    sorted_models = sorted(
        by_model.items(),
        key=lambda kv: -(np.mean(kv[1]["mAP"]) if kv[1]["mAP"] else 0.0),
    )

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(DCOL_W, 3.5), sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.08},
    )

    labels = [m for m, _ in sorted_models]
    x = np.arange(len(labels))

    # Upper panel: stacked fractions on the prediction side (TP + errors).
    pred_totals = [
        sum(d["sum"][k] for k in _TIDE_ORDER) or 1
        for _, d in sorted_models
    ]
    bottoms = np.zeros(len(labels))
    for cat in _TIDE_ORDER:
        fracs = np.array([
            d["sum"][cat] / tot
            for (_, d), tot in zip(sorted_models, pred_totals)
        ])
        ax_top.bar(
            x, fracs, bottom=bottoms,
            color=_TIDE_COLORS[cat], edgecolor="white", linewidth=0.5,
            label=cat, zorder=3,
        )
        bottoms += fracs
    ax_top.set_ylim(0, 1.0)
    ax_top.set_ylabel("Prediction share")
    ax_top.grid(True, axis="y", alpha=0.3, linewidth=0.4)
    ax_top.set_axisbelow(True)
    _remove_chartjunk(ax_top)
    ax_top.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.22),
        ncol=len(_TIDE_ORDER), columnspacing=1.0, handletextpad=0.4,
        fontsize=7, frameon=False,
    )

    # Lower panel: missed-GT rate (missed / (TP + missed)) — the recall
    # complement, kept on its own axis so it does not distort fractions.
    miss_rate = np.array([
        d["sum"]["missed"] / max(d["sum"]["TP"] + d["sum"]["missed"], 1)
        for _, d in sorted_models
    ])
    ax_bot.bar(
        x, miss_rate, color=_TIDE_COLORS["missed"],
        edgecolor="white", linewidth=0.5, zorder=3,
    )
    ax_bot.set_ylabel("Missed rate")
    ax_bot.set_ylim(0, max(miss_rate.max() * 1.15, 0.05))
    ax_bot.grid(True, axis="y", alpha=0.3, linewidth=0.4)
    ax_bot.set_axisbelow(True)
    _remove_chartjunk(ax_bot)

    # Family tick-label colouring.
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels, rotation=30, ha="right")
    for tl, (m, d) in zip(ax_bot.get_xticklabels(), sorted_models):
        tl.set_color(FAMILY_COLORS[d["fam"]])

    fig.subplots_adjust(left=0.085, right=0.98, top=0.88, bottom=0.22)
    _emit_pdf(fig, out_dir, "tide_stacked_bar.pdf")


# ──────────────────────────────────────────────────────────────────────
# F10 — Latency scaling vs input length (Q4: quadratic-attention story)
# Directive: "Measure how latency and memory scale with sequence length
# — that's the quadratic-attention question made concrete."
# ──────────────────────────────────────────────────────────────────────
def generate_latency_scaling(
    records: list[dict],
    out_dir: pathlib.Path,
    *,
    head: str | None = "fcos",
    scaling_key: str = "latency_scaling",
) -> None:
    """Plot latency median vs input length. Each record is expected to
    carry ``{scaling_key: {input_length: median_ms}}`` (a dict keyed by
    int length). Records that don't have it are skipped.

    Falls back to a placeholder figure if no record has scaling data, so
    the plot stays generatable before the Phase-3 benchmark runs.
    """
    apply_publication_style()
    rows = []
    for r in _filter_records(records, head=head, task="detection"):
        sc = r.get(scaling_key)
        if not sc or not isinstance(sc, dict):
            continue
        pts = []
        for L, ms in sc.items():
            try:
                pts.append((int(L), float(ms)))
            except (TypeError, ValueError):
                continue
        if pts:
            rows.append((r["model"], family_of(r["model"]), sorted(pts)))

    fig, ax = plt.subplots(figsize=FIG_DOUBLE)
    if not rows:
        ax.text(
            0.5, 0.5,
            "Latency scaling data not present in run JSONs yet.\n"
            f"Populate {scaling_key!r} via detseg.latency_bench.scaling_benchmark\n"
            "on each checkpoint, then regenerate this figure.",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=9, color="0.25", style="italic",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor="0.6", alpha=0.9),
        )
        ax.set_axis_off()
        fig.subplots_adjust(left=0.05, right=0.98, top=0.97, bottom=0.05)
        _emit_pdf(fig, out_dir, "latency_scaling.pdf")
        return

    # Average across seeds if several rows share the same model.
    by_model: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for m, fam, pts in rows:
        for L, ms in pts:
            by_model[(m, fam)][L].append(ms)
    for (m, fam), per_L in sorted(by_model.items()):
        Ls = sorted(per_L)
        ys = [float(np.mean(per_L[L])) for L in Ls]
        ax.plot(
            Ls, ys, color=_color(m),
            marker=_marker(m), linestyle=_linestyle(m), linewidth=1.2,
            markersize=5, markeredgecolor="white", markeredgewidth=0.3,
            label=m,
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Input length (samples)  [log$_2$]")
    ax.set_ylabel("Median inference latency (ms)  [log]")
    all_L = sorted({L for _, _, pts in rows for L, _ in pts})
    ax.set_xticks(all_L)
    ax.set_xticklabels([f"{L:,}" if L < 10000 else f"{L // 1024}K" for L in all_L])
    ax.grid(True, which="major", alpha=0.30, linewidth=0.4)
    ax.grid(True, which="minor", alpha=0.12, linewidth=0.3)
    _remove_chartjunk(ax)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22),
        ncol=min(7, len(by_model)), frameon=False, fontsize=7,
        handletextpad=0.4, columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.27)
    _emit_pdf(fig, out_dir, "latency_scaling.pdf")


# Default class-name tuple used by generate_confusion_matrix.
CLASS_NAMES_DEFAULT = ("2um", "4um", "10um")


def _infer_class_names(records: list[dict]) -> tuple[str, ...] | None:
    for rec in records:
        names = rec.get("class_names")
        if isinstance(names, list) and names:
            return tuple(str(name) for name in names)
    return None


# ──────────────────────────────────────────────────────────────────────
# F6 — Confusion matrix at F1-optimal threshold (Q2)
# Directive: "A confusion matrix at your operating threshold, using
# matched detections — confusions between semantically similar classes
# are often architecture-dependent."
# ──────────────────────────────────────────────────────────────────────
def _format_pct(v: float) -> str:
    """Render a [0, 1] fraction as a percentage string for cell labels."""
    if v <= 0:
        return "0%"
    if v >= 0.10:
        return f"{v*100:.0f}%"
    return f"{v*100:.1f}%"


def _render_confusion_panel(
    ax,
    cm,
    cm_norm,
    *,
    K: int,
    class_names: tuple,
    model: str,
    fam: str,
    log_norm: bool,
    log_vmin: float,
    power_gamma: float | None,
    cell_fontsize: float = 6.5,
    tick_fontsize: float = 7,
    axis_label_fontsize: float = 8,
    badge_fontsize: float = 8,
    badge_above_axes: bool = False,
):
    """Draw a single confusion matrix on ``ax`` and return the image artist.

    Common renderer used by both the small-multiples and per-model
    layouts; font sizes are caller-tunable so a single-panel figure can
    enlarge text without bloating the small-multiples grid.
    """
    from matplotlib.colors import LogNorm, PowerNorm

    if log_norm:
        cm_disp = np.maximum(cm_norm, log_vmin)
        norm = LogNorm(vmin=log_vmin, vmax=1.0)
        im = ax.imshow(cm_disp, cmap="Blues", norm=norm, aspect="equal")
    elif power_gamma is not None:
        norm = PowerNorm(gamma=power_gamma, vmin=0.0, vmax=1.0)
        im = ax.imshow(cm_norm, cmap="Blues", norm=norm, aspect="equal")
    else:
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    ax.set_xticks(range(K + 1))
    ax.set_yticks(range(K + 1))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=tick_fontsize)
    ax.set_yticklabels(class_names, fontsize=tick_fontsize)
    ax.set_xlabel("Predicted", fontsize=axis_label_fontsize)
    ax.set_ylabel("Ground truth", fontsize=axis_label_fontsize)

    log_span = math.log10(1.0) - math.log10(log_vmin) if log_norm else None
    for i in range(K + 1):
        for j in range(K + 1):
            v = float(cm_norm[i, j])
            raw = int(cm[i, j])
            if log_norm:
                v_clip = max(v, log_vmin)
                pos = (math.log10(v_clip) - math.log10(log_vmin)) / log_span
                txt_color = "white" if pos > 0.5 else "0.15"
            elif power_gamma is not None:
                threshold = 0.5 ** (1.0 / power_gamma)
                txt_color = "white" if v > threshold else "0.15"
            else:
                txt_color = "white" if v > 0.5 else "0.15"
            ax.text(
                j, i, f"{_format_pct(v)}\n({raw})",
                ha="center", va="center",
                fontsize=cell_fontsize, color=txt_color, linespacing=0.9,
            )

    if badge_above_axes:
        # Place the model name above the axes (no overlap with data
        # cells, no ax.set_title — sits in the figure margin).
        ax.text(
            0.5, 1.02, model,
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=badge_fontsize, fontweight="bold",
            color=FAMILY_COLORS[fam],
        )
    else:
        ax.text(
            0.02, 0.98, model,
            transform=ax.transAxes, ha="left", va="top",
            fontsize=badge_fontsize, fontweight="bold",
            color=FAMILY_COLORS[fam],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="0.7", alpha=0.85),
        )
    return im


def generate_confusion_matrix(
    records: list[dict],
    out_dir: pathlib.Path,
    *,
    head: str | None = "fcos",
    class_names: Iterable[str] | None = None,
    models: Iterable[str] | None = None,
    representatives_per_family: int = 1,
    log_norm: bool = False,
    log_vmin: float = 1e-3,
    power_gamma: float | None = None,
    per_model_separate: bool = False,
    show_colorbar: bool = True,
) -> None:
    """Confusion matrices, either as small-multiples or one PDF per model.

    If ``models`` is given, plot exactly those (in order). Otherwise
    pick up to ``representatives_per_family`` top-mAP backbones per
    family so each family has at least one panel.

    Three colour-scale modes (mutually exclusive, checked in this order):

    - ``log_norm=True``: ``LogNorm(log_vmin, 1)`` — strongest stretch on
      low values; contrast is mostly spent below 0.1.
    - ``power_gamma`` set (e.g. 0.5): ``PowerNorm(gamma)`` — smooth
      interpolation between linear (gamma=1) and log (gamma→0). Use
      ``0.5`` (square-root) as the canonical "between" option.
    - default: linear ``[0, 1]``.

    Layout:

    - ``per_model_separate=False`` (default): all panels in one
      ``confusion_matrix_at_f1[_<mode>].pdf``.
    - ``per_model_separate=True``: one PDF per backbone, suffixed with
      ``_<model>``. Single-panel figures use a square ``COL_W × COL_W``
      canvas and slightly larger fonts since each panel has more space.
      The colorbar is dropped by default in this mode (override via
      ``show_colorbar=True``) — values are already labelled in % per
      cell, so the explicit scale is redundant.
    """
    apply_publication_style()
    if class_names is None:
        class_names = _infer_class_names(records) or CLASS_NAMES_DEFAULT
    class_names = tuple(class_names) + ("bg / missed",)
    K = len(class_names) - 1

    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in _filter_records(records, head=head, task="detection", models=models):
        if r.get("test_confusion_at_f1") is None:
            continue
        by_model[r["model"]].append(r)
    if not by_model:
        print(f"  [confusion_matrix] no runs with test_confusion_at_f1 for head={head}")
        return

    if models is not None:
        panels = [(m, family_of(m)) for m in models if m in by_model]
    else:
        # One representative per family: the backbone with the highest
        # mean mAP@0.5 within the family.
        by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for m, recs in by_model.items():
            avg_map = float(np.mean([r.get("test_mAP@0.5") or 0.0 for r in recs]))
            by_family[family_of(m)].append((m, avg_map))
        panels = []
        for fam in FAMILY_ORDER:
            fam_models = sorted(by_family.get(fam, []), key=lambda x: -x[1])
            panels.extend((m, fam) for m, _ in fam_models[:representatives_per_family])
    if not panels:
        print("  [confusion_matrix] no representative models selected")
        return

    # Pre-compute per-model summed + row-normalised matrices once.
    panel_data = []
    for model, fam in panels:
        cms = [np.asarray(rec["test_confusion_at_f1"], dtype=np.float64)
               for rec in by_model[model]]
        cm = np.sum(cms, axis=0)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1e-9), 0.0)
        panel_data.append((model, fam, cm, cm_norm))

    # Filename mode tag.
    if log_norm:
        mode_tag = "_log"
        cbar_label = f"Row-normalised count (recall, log scale ≥ {log_vmin:g})"
    elif power_gamma is not None:
        gamma_tag = f"{power_gamma:g}".replace(".", "p")
        mode_tag = f"_pow{gamma_tag}"
        cbar_label = f"Row-normalised count (recall, gamma={power_gamma:g})"
    else:
        mode_tag = ""
        cbar_label = "Row-normalised count (recall)"

    if per_model_separate:
        # One PDF per backbone, single-panel canvas COL_W × COL_W.
        # Larger fonts than small-multiples since each panel has more room.
        # Badge moves above the axes so the on-diagonal cells (the most
        # informative) stay fully visible. Cell font 9 pt fills ~60 % of
        # the cell height — comfortable visual weight without crowding
        # the longer raw-count strings like "(11576)".
        for model, fam, cm, cm_norm in panel_data:
            fig, ax = plt.subplots(figsize=(COL_W, COL_W))
            im = _render_confusion_panel(
                ax, cm, cm_norm,
                K=K, class_names=class_names, model=model, fam=fam,
                log_norm=log_norm, log_vmin=log_vmin, power_gamma=power_gamma,
                cell_fontsize=9, tick_fontsize=8,
                axis_label_fontsize=9, badge_fontsize=10,
                badge_above_axes=True,
            )
            # left=0.26 reserves room for "Ground truth" (rotated) +
            # the wide "bg / missed" tick label; top=0.91 leaves a
            # strip for the above-axes model badge.
            if show_colorbar:
                fig.subplots_adjust(left=0.26, right=0.82, top=0.91, bottom=0.22)
                cax = fig.add_axes([0.85, 0.22, 0.025, 0.69])
                fig.colorbar(im, cax=cax, label=cbar_label)
            else:
                fig.subplots_adjust(left=0.26, right=0.97, top=0.91, bottom=0.22)
            fname = f"confusion_matrix_at_f1{mode_tag}_{model}.pdf"
            _emit_pdf(fig, out_dir, fname)
        return

    # Small-multiples (legacy): all panels in a single figure.
    n = len(panel_data)
    n_cols = min(n, 3)
    n_rows = math.ceil(n / n_cols)
    side = COL_W * 1.05
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(side * n_cols, side * n_rows * 0.95),
        squeeze=False,
    )
    im = None
    for idx, (model, fam, cm, cm_norm) in enumerate(panel_data):
        r_row, c_col = divmod(idx, n_cols)
        ax = axes[r_row][c_col]
        im = _render_confusion_panel(
            ax, cm, cm_norm,
            K=K, class_names=class_names, model=model, fam=fam,
            log_norm=log_norm, log_vmin=log_vmin, power_gamma=power_gamma,
            cell_fontsize=6.5, tick_fontsize=7,
            axis_label_fontsize=8, badge_fontsize=8,
        )
    for idx in range(n, n_rows * n_cols):
        r_row, c_col = divmod(idx, n_cols)
        axes[r_row][c_col].set_visible(False)

    fig.subplots_adjust(left=0.08, right=0.88, top=0.96, bottom=0.12,
                        wspace=0.35, hspace=0.40)
    if show_colorbar and im is not None:
        cax = fig.add_axes([0.90, 0.15, 0.015, 0.70])
        fig.colorbar(im, cax=cax, label=cbar_label)
    fname = f"confusion_matrix_at_f1{mode_tag}.pdf"
    _emit_pdf(fig, out_dir, fname)


# ──────────────────────────────────────────────────────────────────────
# F13 — Cross-head comparison (Q5: head philosophy)
# Directive: "DETR-style set prediction doesn't need NMS — make sure
# your evaluation doesn't hide it."
# ──────────────────────────────────────────────────────────────────────
_HEAD_COLORS = {
    "yolo": "#0072B2",   # blue (OI)
    "fcos": "#D55E00",   # vermillion (OI)
    "detr": "#117733",   # dark green (Tol)
}
_HEAD_ORDER = ("yolo", "fcos", "detr")


def generate_cross_head_comparison(
    records: list[dict],
    out_dir: pathlib.Path,
    *,
    metric: str = "test_mAP@0.5",
    heads: Iterable[str] = _HEAD_ORDER,
) -> None:
    apply_publication_style()
    heads = tuple(heads)

    # Gather per-model, per-head mean ± std.
    by_mh: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in _filter_records(records, task="detection"):
        h = _pick(r, "head", default="yolo")
        val = r.get(metric)
        if val is None or val != val:
            continue
        by_mh[(r["model"], h)].append(float(val))
    if not by_mh:
        print(f"  [cross_head] no records with metric={metric}")
        return

    # Pick the set of models that appear for at least one head, order by
    # their family then by their best (over heads) mean metric.
    models = sorted({m for m, _ in by_mh})
    fam_rank = {f: i for i, f in enumerate(FAMILY_ORDER)}

    def _best_mean(m: str) -> float:
        bests = []
        for h in heads:
            vals = by_mh.get((m, h), [])
            if vals:
                bests.append(float(np.mean(vals)))
        return max(bests) if bests else 0.0

    models.sort(key=lambda m: (fam_rank.get(family_of(m), 99), -_best_mean(m)))

    n_models = len(models)
    n_heads = len(heads)
    bar_w = 0.80 / n_heads
    x = np.arange(n_models)

    fig, ax = plt.subplots(figsize=(DCOL_W, 3.0))
    for hi, h in enumerate(heads):
        means = []
        stds = []
        for m in models:
            vals = by_mh.get((m, h), [])
            if vals:
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            else:
                means.append(np.nan)
                stds.append(0.0)
        means_arr = np.asarray(means)
        stds_arr = np.asarray(stds)
        valid = ~np.isnan(means_arr)
        offsets = (hi - (n_heads - 1) / 2) * bar_w
        ax.bar(
            x[valid] + offsets, means_arr[valid], bar_w,
            yerr=stds_arr[valid] if stds_arr[valid].any() else None,
            color=_HEAD_COLORS.get(h, "0.5"),
            edgecolor="white", linewidth=0.6,
            error_kw=dict(ecolor="0.25", elinewidth=0.7, capsize=2.0),
            label=h, zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    # Colour x-tick labels by family so rank + family are both legible.
    for tl, m in zip(ax.get_xticklabels(), models):
        tl.set_color(FAMILY_COLORS[family_of(m)])
    ax.set_ylabel(metric)
    ax.set_ylim(0.0, max(1.0, np.nanmax([
        (np.mean(v) + (np.std(v, ddof=1) if len(v) > 1 else 0.0))
        for v in by_mh.values()
    ]) * 1.1))
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)
    _remove_chartjunk(ax)
    ax.legend(
        loc="upper right", frameon=True, framealpha=0.85,
        fontsize=7, title="Head", title_fontsize=7,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.22)
    _emit_pdf(fig, out_dir, "cross_head_comparison.pdf")


# ──────────────────────────────────────────────────────────────────────
# F2 — Pareto mAP vs latency (desktop + embedded proxy)
# Directive: "a second one of mAP vs latency on the embedded target".
# ──────────────────────────────────────────────────────────────────────
def generate_pareto_map_vs_latency_embedded(
    records: list[dict],
    out_dir: pathlib.Path,
    *,
    head: str | None = "fcos",
    desktop_key: str = "embed/latency_median_ms_cuda",
    embedded_key: str = "embed/latency_median_ms_onnx_cpu",
    embedded_fallback_key: str = "embed/latency_median_ms_cpu",
    embedded_label: str = "CPU desktop (proxy for embedded)",
) -> None:
    """Two-panel Pareto: mAP vs latency on desktop GPU (left) and on an
    embedded proxy (right).

    The embedded panel uses ``embedded_key`` (typically ONNX Runtime
    CPU) when present, and falls back to ``embedded_fallback_key`` (PyTorch
    desktop CPU) otherwise — desktop CPU is a reasonable proxy for a
    target like a Cortex-M / Jetson when no real embedded target is
    measured. The default ``desktop_key`` is the CUDA latency from
    detseg.postprocess; the legacy ``latency_median_ms`` is also tried
    as a fallback for older JSONs that only had a single number.
    """
    apply_publication_style()
    recs = _filter_records(records, head=head, task="detection")

    # Promote the embedded fallback when the preferred ONNX key is absent.
    if not any(r.get(embedded_key) is not None for r in recs):
        embedded_key = embedded_fallback_key

    # Aggregate mean latency/accuracy per model for both targets.
    agg: dict[str, dict] = {}
    for r in recs:
        acc = r.get("test_mAP@0.5")
        if acc is None or acc != acc:
            continue
        # Desktop fallback chain: postprocess CUDA -> legacy single key.
        lat_d = r.get(desktop_key) or r.get("latency_median_ms")
        lat_e = r.get(embedded_key)
        entry = agg.setdefault(r["model"], {
            "family": family_of(r["model"]),
            "acc": [],
            "lat_d": [],
            "lat_e": [],
        })
        entry["acc"].append(float(acc))
        if lat_d is not None:
            entry["lat_d"].append(float(lat_d))
        if lat_e is not None:
            entry["lat_e"].append(float(lat_e))

    if not agg:
        print(f"  [pareto_latency_embedded] no runs for head={head}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(DCOL_W, 3.2))
    panels = [
        (axes[0], "lat_d", "Desktop GPU latency (ms)", True),
        (axes[1], "lat_e", f"{embedded_label} latency (ms)", True),
    ]

    for ax, lat_key, xlabel, log_x in panels:
        pts = []
        for m, d in agg.items():
            if not d[lat_key] or not d["acc"]:
                continue
            lat_mean = float(np.mean(d[lat_key]))
            acc_mean = float(np.mean(d["acc"]))
            acc_std = float(np.std(d["acc"], ddof=1)) if len(d["acc"]) > 1 else 0.0
            pts.append((m, d["family"], lat_mean, acc_mean, acc_std))

        if not pts:
            ax.text(
                0.5, 0.5,
                f"'{lat_key}' not present in run JSONs yet.\n"
                "Populate via detseg.latency_bench\n"
                "and re-run plotting.",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=8, color="0.3", style="italic",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          edgecolor="0.6", alpha=0.9),
            )
            ax.set_axis_off()
            continue

        for m, fam, lat, acc, sd in pts:
            ax.errorbar(
                lat, acc, yerr=sd if sd > 0 else None,
                color=_color(m), ecolor=_color(m),
                marker=_marker(m), markersize=7,
                markeredgecolor="white", markeredgewidth=0.5,
                linestyle="none", elinewidth=0.7, capsize=2.0,
                label=m, zorder=3,
            )

        def _pareto(points):
            order = sorted(range(len(points)), key=lambda i: points[i][0])
            front, best = [], -np.inf
            for i in order:
                if points[i][1] > best:
                    front.append(i)
                    best = points[i][1]
            return front

        p = [(e[2], e[3]) for e in pts]
        idx = _pareto(p)
        front = sorted([(p[i][0], p[i][1]) for i in idx])
        if front:
            xs = [f[0] for f in front]
            ys = [f[1] for f in front]
            ax.plot(xs, ys, color="black", linestyle="--",
                    linewidth=1.2, alpha=0.9, zorder=4)
            ax.scatter(xs, ys, facecolor="none", edgecolor="black",
                       linewidth=0.8, s=90, zorder=5)

        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, which="major", alpha=0.30, linewidth=0.4)
        _remove_chartjunk(ax)

    axes[0].set_ylabel(r"test $\mathrm{mAP}@0.5$")

    # Per-backbone legend (color + marker), shared across both panels,
    # placed below the figure so it doesn't crowd either Pareto front.
    from matplotlib.lines import Line2D
    model_handles = [
        Line2D([0], [0], marker=_marker(m), color=_color(m),
               linestyle="none", markersize=6,
               markeredgecolor="white", markeredgewidth=0.5,
               label=m)
        for m in agg
    ]
    fig.legend(
        handles=model_handles, loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=min(len(model_handles), 8), frameon=False, fontsize=7,
        handletextpad=0.4, columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.96, bottom=0.20, wspace=0.22)
    _emit_pdf(fig, out_dir, "pareto_map_vs_latency_embedded.pdf")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--detection-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/detection/detseg_output",
        help="Directory holding detection runs/ and summary.csv",
    )
    p.add_argument(
        "--segmentation-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/segmentation/detseg_output_seg",
        help="Directory holding segmentation runs/ and summary.csv",
    )
    p.add_argument(
        "--out-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/combined/detseg_output_combined/figures",
        help="Destination directory for the 4 vector PDFs",
    )
    p.add_argument(
        "--dataset-yaml", type=str,
        default="datasets/processed/yolo-v3/v1/dataset.yaml",
        help="dataset.yaml used to derive the real-time window duration",
    )
    p.add_argument(
        "--signal-duration-ms", type=float, default=None,
        help="Override the signal-window duration (ms). Takes precedence "
             "over --dataset-yaml when set.",
    )
    p.add_argument(
        "--default-input-length", type=int, default=None,
        help="Fallback input length used for the accuracy-vs-length plot "
             "when run JSONs do not carry the field.",
    )
    p.add_argument(
        "--models", type=str, default=None,
        help="Comma-separated list of model names to keep for the "
             "scope-sensitive figures (length, rtf, confusion). Useful for "
             "scoping a sweep figure to a sub-zoo (e.g. 'fcn1d,convnext1d,"
             "swin1d,patchtst' for the CNN-vs-Transformer comparison). "
             "Default: keep every model present in the runs/ directory.",
    )
    p.add_argument(
        "--confusion-gamma", type=float, default=0.5,
        help="PowerNorm exponent for the confusion_pow variant. 1.0 = "
             "linear, 0.5 = square-root (canonical between-linear-and-log), "
             "0.3 ≈ closer to log. Default: 0.5.",
    )
    p.add_argument(
        "--confusion-log-vmin", type=float, default=1e-3,
        help="Floor of the LogNorm scale for confusion_log. Cells below "
             "this fraction render as the lightest blue. Default: 1e-3.",
    )
    p.add_argument(
        "--confusion-per-model",
        action=argparse.BooleanOptionalAction, default=False,
        help="Emit one PDF per backbone (single-panel COL_W × COL_W canvas, "
             "no colorbar by default) instead of small-multiples. Pair with "
             "--no-confusion-colorbar / --confusion-colorbar to override.",
    )
    p.add_argument(
        "--confusion-colorbar",
        action=argparse.BooleanOptionalAction, default=None,
        help="Force the colorbar on/off. Default behaviour: on for small-"
             "multiples, off for --confusion-per-model (cells already "
             "carry % labels so the bar is redundant).",
    )
    p.add_argument(
        "--figures", type=str, default="all",
        help="Comma-separated subset: latency,size,rtf,length,seed_variance,"
             "pareto_macs,macs_grid,tide,confusion,lat_scaling,cross_head,"
             "pareto_lat_embedded (default: all)",
    )
    p.add_argument(
        "--head-filter", type=str, default="fcos",
        help="Filter runs by detection head. Default 'fcos' matches the "
             "directive's 'common head' recommendation.",
    )
    return p


_ALL_FIGURES = {
    # Top-line accuracy/cost story
    "seed_variance", "pareto_macs", "macs_grid",
    # Where do the wins/losses come from
    "tide", "confusion", "confusion_log", "confusion_pow",
    # Deployability
    "latency", "rtf", "lat_scaling", "pareto_lat_embedded",
    # Methodological / ablation
    "cross_head",
    # Optional / placeholder
    "length",
}
# 'size' (accuracy_size_grid) is intentionally excluded from "all":
# at a fixed --param-budget the model-size axis collapses into a
# single vertical cluster. Pass --figures size explicitly if needed.


def _parse_figures(s: str) -> set[str]:
    if s == "all":
        return set(_ALL_FIGURES)
    return {x.strip() for x in s.split(",") if x.strip()}


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    det_dir = pathlib.Path(args.detection_dir) if args.detection_dir else None
    seg_dir = pathlib.Path(args.segmentation_dir) if args.segmentation_dir else None
    out_dir = pathlib.Path(args.out_dir)

    records = _load_runs(det_dir, seg_dir)
    if not records:
        print("No run JSONs found — nothing to plot.")
        return 1

    # Infer N_point and f_s from dataset.yaml. These feed both the
    # accuracy-vs-length default and the RTF axis label (ρ = N_point /
    # (τ · f_s)). default_L falls back to N_point when not provided.
    default_L = args.default_input_length
    n_points: float | None = None
    fs_hz: float | None = None
    if args.dataset_yaml:
        try:
            import yaml  # type: ignore
            with open(args.dataset_yaml) as f:
                cfg = yaml.safe_load(f)
            sig = (cfg or {}).get("signal_lengths") or {}
            n_points = sig.get("particles") or sig.get("noise")
            fs_hz = (cfg or {}).get("sampling_frequency_hz")
            if default_L is None:
                default_L = n_points
        except Exception:
            pass

    # Signal duration (ms) for the real-time factor plot.
    if args.signal_duration_ms is not None:
        sig_dur = float(args.signal_duration_ms)
    else:
        sig_dur = _load_signal_duration(
            pathlib.Path(args.dataset_yaml) if args.dataset_yaml else None
        )

    # Scope filter for the per-zoo figures (length, rtf, confusion).
    scope_models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models else None
    )

    want = _parse_figures(args.figures)
    print(f"Emitting figures to {out_dir} — {sorted(want)}")
    if scope_models is not None:
        print(f"  scope models (length/rtf/confusion only): {scope_models}")
    if "latency" in want:
        generate_error_rate_vs_latency(records, out_dir, head=args.head_filter)
    if "size" in want:
        generate_accuracy_size_grid(records, out_dir, head=args.head_filter)
    if "macs_grid" in want:
        generate_accuracy_macs_grid(records, out_dir, head=args.head_filter)
    if "rtf" in want:
        generate_real_time_factor(
            records, out_dir, sig_dur,
            n_points=n_points, fs_hz=fs_hz, head=args.head_filter,
            models=scope_models,
        )
    if "length" in want:
        generate_accuracy_vs_length(
            records, out_dir, default_L, head=args.head_filter,
            models=scope_models,
        )
    if "seed_variance" in want:
        generate_seed_variance_headline(records, out_dir, head=args.head_filter)
    if "pareto_macs" in want:
        generate_pareto_map_vs_macs(records, out_dir, head=args.head_filter)
    if "tide" in want:
        generate_tide_stacked_bar(records, out_dir, head=args.head_filter)
    if "lat_scaling" in want:
        generate_latency_scaling(records, out_dir, head=args.head_filter)
    # Confusion-matrix layout: --confusion-per-model emits one PDF per
    # backbone; the colorbar default flips with the layout (off when
    # per-model) but --confusion-colorbar overrides either way.
    cb_default = not args.confusion_per_model
    show_colorbar = (
        cb_default if args.confusion_colorbar is None else args.confusion_colorbar
    )
    confusion_kwargs = dict(
        head=args.head_filter, models=scope_models,
        per_model_separate=args.confusion_per_model,
        show_colorbar=show_colorbar,
    )
    if "confusion" in want:
        generate_confusion_matrix(records, out_dir, **confusion_kwargs)
    if "confusion_log" in want:
        generate_confusion_matrix(
            records, out_dir,
            log_norm=True, log_vmin=args.confusion_log_vmin,
            **confusion_kwargs,
        )
    if "confusion_pow" in want:
        generate_confusion_matrix(
            records, out_dir,
            power_gamma=args.confusion_gamma,
            **confusion_kwargs,
        )
    if "cross_head" in want:
        generate_cross_head_comparison(records, out_dir)
    if "pareto_lat_embedded" in want:
        generate_pareto_map_vs_latency_embedded(records, out_dir, head=args.head_filter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
