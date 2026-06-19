"""Retroactively enrich `yolo_dataset_v2_fixed2/` with the two artefacts
that were missing from the audit:

1. ``dataset.yaml`` is augmented with:
   - ``generation_params`` — best-effort recovery of the parameters that
     produced this dataset. Since the original yaml does not archive
     them, we use the defaults of ``generate_yolo_dataset.py`` at the
     time of generation, AND clearly mark them as ``inferred=true`` so
     downstream readers know the values are not authoritative.
   - ``audit_results`` — empirically measured tracking quality
     (envelope inside/outside ratio per class), event-duration
     distributions, rejection breakdown. These ARE authoritative.
   - ``caveats`` — explicit list of reproducibility limitations.

2. ``audit_tracking.pdf`` (and a `.png` mirror) — 2x2 small-multiples
   layout following ``plotting-criteria.md``:
   - (a) Tracking ratio distribution per class (violin/box).
   - (b) Event-duration distribution per class (box).
   - (c) Class balance per split (stacked horizontal bar).
   - (d) Rejection reasons (horizontal bar, by class).

Run::

    python enrich_dataset_v2_fixed2.py [--dataset yolo_dataset_v2_fixed2]
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.signal import hilbert

P1_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(P1_ROOT) not in sys.path:
    sys.path.insert(0, str(P1_ROOT))

from detseg.data.event_detection import FFT_calc, butter_bandpass_filter

# Re-use the project plotting helpers so the audit figure follows the
# same conventions as every other PDF in the paper.
from detseg.plotting import DCOL_W, apply_publication_style

CLASS_NAMES = ("2um", "4um", "10um")
CLASS_COLORS = {
    "2um":  "#0072B2",   # blue (OI)
    "4um":  "#D55E00",   # vermillion (OI)
    "10um": "#009E73",   # bluish green (OI)
}
SPLIT_COLORS = {
    "train": "#0072B2",
    "val":   "#E69F00",
    "test":  "#882255",
}


# ----------------------------------------------------------------------
# Tracking + duration audit
# ----------------------------------------------------------------------
def measure_tracking(
    dataset: pathlib.Path, fs: int = 2_000_000,
) -> dict:
    """Return per-class lists of tracking ratios and event durations,
    measured directly from the signals + labels on disk.
    """
    out = {c: {"ratios": [], "durations": [], "n_signals": 0} for c in CLASS_NAMES}
    for split in ("train", "val", "test"):
        sig_dir = dataset / split / "signals"
        lbl_dir = dataset / split / "labels"
        if not sig_dir.is_dir():
            continue
        for fn in sorted(os.listdir(lbl_dir)):
            if not fn.endswith(".txt"):
                continue
            stem = fn[:-4]
            if "_aug_" in stem:
                continue
            cls = next((c for c in CLASS_NAMES if stem.startswith(c + "_")), None)
            if cls is None:
                continue
            with open(lbl_dir / fn) as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if not lines:
                continue
            sig_path = sig_dir / (stem + ".npy")
            if not sig_path.exists():
                continue
            signal = np.load(sig_path)
            N = len(signal)

            sig = signal - np.mean(signal)
            try:
                filt = butter_bandpass_filter(sig, 7000, 80000, 4, fs)
            except Exception:
                continue
            filt -= np.mean(filt)
            amp_fft, freq_fft = FFT_calc(filt, fs)
            amp_fft[0] = 0
            doppler = freq_fft[np.argmax(amp_fft)]
            if doppler < 7000 or doppler > 80000:
                continue
            try:
                narrow = butter_bandpass_filter(
                    filt,
                    max(doppler - 7000, 1.0),
                    min(doppler + 7000, fs / 2 - 1000),
                    4, fs,
                )
            except Exception:
                continue
            env = np.abs(hilbert(narrow))

            out[cls]["n_signals"] += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) != 3:
                    continue
                c_norm, w_norm = float(parts[1]), float(parts[2])
                left = int(max(0, (c_norm - w_norm / 2) * N))
                right = int(min(N, (c_norm + w_norm / 2) * N))
                if right <= left:
                    continue
                inside = env[left:right]
                outside = env[np.r_[0:left, right:N]]
                if inside.size == 0 or outside.size == 0:
                    continue
                ratio = inside.mean() / max(outside.mean(), 1e-12)
                out[cls]["ratios"].append(float(ratio))
                out[cls]["durations"].append(int(right - left))
    return out


def measure_split_counts(dataset: pathlib.Path) -> dict:
    """{split: {class: n_signals}} — counts files (not events)."""
    out = {s: {c: 0 for c in (*CLASS_NAMES, "background")}
           for s in ("train", "val", "test")}
    for split in out:
        for fn in os.listdir(dataset / split / "signals"):
            if not fn.endswith(".npy"):
                continue
            stem = fn[:-4]
            cls = next((c for c in CLASS_NAMES if stem.startswith(c + "_")),
                       "background" if stem.startswith("noise_") else None)
            if cls is None:
                continue
            out[split][cls] += 1
    return out


def measure_rejection_breakdown(dataset: pathlib.Path) -> dict:
    """{class: {reason: count}} from rejection_log.csv."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    log = dataset / "rejection_log.csv"
    if not log.exists():
        return {}
    with open(log) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls = row.get("class", "?")
            reason = row.get("reason", "?")
            out[cls][reason] += 1
    return {k: dict(v) for k, v in out.items()}


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
def render_audit_figure(
    tracking: dict, split_counts: dict, rejections: dict,
    out_dir: pathlib.Path,
) -> None:
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(DCOL_W, 5.4))

    # (a) Tracking ratio per class — boxplot with violin overlay; threshold @1.5.
    ax_a = axes[0][0]
    classes = list(CLASS_NAMES)
    data_a = [tracking[c]["ratios"] for c in classes]
    parts = ax_a.violinplot(
        data_a, positions=range(len(classes)), widths=0.7,
        showmedians=True, showextrema=False,
    )
    for body, c in zip(parts["bodies"], classes):
        body.set_facecolor(CLASS_COLORS[c])
        body.set_edgecolor(CLASS_COLORS[c])
        body.set_alpha(0.35)
    if "cmedians" in parts:
        parts["cmedians"].set_color("0.15")
        parts["cmedians"].set_linewidth(1.2)
    ax_a.axhline(1.5, color="black", linestyle="--", linewidth=0.8, zorder=4)
    ax_a.text(
        len(classes) - 0.5, 1.55, " accept threshold (=1.5)",
        ha="right", va="bottom", fontsize=7, color="0.25", style="italic",
    )
    for i, c in enumerate(classes):
        n = len(tracking[c]["ratios"])
        pct_pass = 100.0 * sum(1 for r in tracking[c]["ratios"] if r >= 1.5) / max(n, 1)
        ax_a.text(
            i, ax_a.get_ylim()[1] * 0.97 if data_a[i] else 2.0,
            f"n={n}\n{pct_pass:.1f}% pass",
            ha="center", va="top", fontsize=6.5, color="0.20",
        )
    ax_a.set_xticks(range(len(classes)))
    ax_a.set_xticklabels(classes)
    ax_a.set_ylabel("Tracking ratio  (env_inside / env_outside)")
    ax_a.set_yscale("log")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, axis="y", which="major", alpha=0.3, linewidth=0.4)
    ax_a.set_axisbelow(True)
    ax_a.set_title("(a) Label tracks elevated envelope", loc="left", fontsize=8)

    # (b) Event duration per class — boxplot.
    ax_b = axes[0][1]
    data_b = [tracking[c]["durations"] for c in classes]
    bp = ax_b.boxplot(
        data_b, positions=range(len(classes)), widths=0.5,
        patch_artist=True, showfliers=False,
        medianprops=dict(color="0.15", linewidth=1.2),
    )
    for box, c in zip(bp["boxes"], classes):
        box.set_facecolor(CLASS_COLORS[c])
        box.set_alpha(0.55)
        box.set_edgecolor("0.3")
        box.set_linewidth(0.8)
    ax_b.set_xticks(range(len(classes)))
    ax_b.set_xticklabels(classes)
    ax_b.set_ylabel("Event duration (samples)")
    # Twin y in milliseconds for the embedded story.
    ax_b_ms = ax_b.twinx()
    fs = 2_000_000.0
    lo, hi = ax_b.get_ylim()
    ax_b_ms.set_ylim(lo / fs * 1000.0, hi / fs * 1000.0)
    ax_b_ms.set_ylabel("Event duration (ms)")
    ax_b_ms.spines["top"].set_visible(False)
    ax_b.spines["top"].set_visible(False)
    ax_b.grid(True, axis="y", alpha=0.3, linewidth=0.4)
    ax_b.set_axisbelow(True)
    ax_b.set_title("(b) Detected event duration per class", loc="left", fontsize=8)

    # (c) Class balance per split — stacked horizontal bar.
    ax_c = axes[1][0]
    splits = list(split_counts.keys())
    bottom = np.zeros(len(splits))
    for cls in (*CLASS_NAMES, "background"):
        vals = np.array([split_counts[s].get(cls, 0) for s in splits])
        color = CLASS_COLORS.get(cls, "0.6")
        ax_c.barh(
            splits, vals, left=bottom, color=color,
            edgecolor="white", linewidth=0.7, label=cls,
        )
        # Inline labels for non-trivial bins.
        for i, v in enumerate(vals):
            if v > 0:
                ax_c.text(
                    bottom[i] + v / 2, i, str(v),
                    ha="center", va="center", fontsize=6.5, color="white",
                    fontweight="bold",
                )
        bottom += vals
    ax_c.set_xlabel("Signals per split")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.invert_yaxis()
    ax_c.legend(
        loc="lower center", bbox_to_anchor=(0.5, -0.42),
        ncol=4, frameon=False, fontsize=7, columnspacing=1.0,
        handletextpad=0.4,
    )
    ax_c.set_title("(c) Stratified split balance", loc="left", fontsize=8)

    # (d) Rejection reasons — grouped horizontal bar (per class).
    ax_d = axes[1][1]
    if rejections:
        reasons = sorted(
            {r for d in rejections.values() for r in d.keys()},
            key=lambda r: -sum(d.get(r, 0) for d in rejections.values()),
        )[:6]   # cap at 6 most frequent
        y = np.arange(len(reasons))
        bar_h = 0.8 / len(CLASS_NAMES)
        for i, cls in enumerate(CLASS_NAMES):
            vals = [rejections.get(cls, {}).get(r, 0) for r in reasons]
            offset = (i - (len(CLASS_NAMES) - 1) / 2) * bar_h
            ax_d.barh(
                y + offset, vals, bar_h,
                color=CLASS_COLORS[cls], edgecolor="white", linewidth=0.5,
                label=cls,
            )
        ax_d.set_yticks(y)
        ax_d.set_yticklabels(reasons, fontsize=7)
        ax_d.set_xlabel("Rejected raw signals (count)")
        ax_d.invert_yaxis()
        ax_d.legend(
            loc="lower right", frameon=True, framealpha=0.85,
            fontsize=7, ncol=1,
        )
    else:
        ax_d.text(
            0.5, 0.5, "rejection_log.csv not found",
            transform=ax_d.transAxes, ha="center", va="center",
            fontsize=8, color="0.3", style="italic",
        )
        ax_d.set_axis_off()
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(True, axis="x", alpha=0.3, linewidth=0.4)
    ax_d.set_axisbelow(True)
    ax_d.set_title("(d) Rejection breakdown by class", loc="left", fontsize=8)

    fig.subplots_adjust(
        left=0.10, right=0.92, top=0.95, bottom=0.16,
        wspace=0.35, hspace=0.55,
    )
    # Save PDF + PNG mirror from the same figure before closing it.
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "audit_tracking.pdf"
    png_path = out_dir / "audit_tracking.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {pdf_path}")
    print(f"  Saved {png_path}")


# ----------------------------------------------------------------------
# YAML enrichment
# ----------------------------------------------------------------------
def enrich_yaml(
    yaml_path: pathlib.Path,
    tracking: dict, rejections: dict,
) -> None:
    """Augment the dataset.yaml with generation_params (inferred) +
    audit_results (measured) + caveats. Idempotent."""
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f) or {}

    # If the yaml already carries an authoritative generation_params block
    # (produced by generate_yolo_dataset.py at generation time, marked
    # without an `inferred: true` flag), do NOT overwrite it. Only the
    # legacy v2_fixed2 case (no generation_params at all, or marked
    # inferred) needs the inferred-defaults fallback.
    existing_gp = cfg.get("generation_params") or {}
    if not existing_gp or existing_gp.get("inferred"):
        cfg["generation_params"] = {
            "inferred": True,
            "comment": (
                "Reconstructed from generate_yolo_dataset.py defaults at the "
                "time the dataset was generated (~April 2026). Not "
                "authoritative -- regenerate with --audit-strict if exact "
                "reproducibility is required."
            ),
            "seed": 42,
            "detector": {
                "version": "v2",
                "threshold_frac": 0.30,
                "peak_ratio": 1.5,
                "relaxed_peak_ratio": 1.2,
                "smooth_window": 200,
                "min_prominence_frac": 0.15,
                "min_height_frac": 0.15,
                "min_distance": 800,
                "min_peak_width": 50,
                "local_snr_min": 5.0,
                "tracking_ratio_min": 1.5,
                "max_events": 5,
                "retry_gaussian": True,
            },
            "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        }

    # ---- audit_results: measured *now* against the on-disk artefacts.
    audit = {}
    for cls in CLASS_NAMES:
        ratios = tracking[cls]["ratios"]
        durations = tracking[cls]["durations"]
        if not ratios:
            audit[cls] = {"events": 0}
            continue
        ratios_np = np.asarray(ratios, dtype=np.float64)
        dur_np = np.asarray(durations, dtype=np.int64)
        audit[cls] = {
            "events": int(len(ratios)),
            "tracking_ratio": {
                "p50": float(np.median(ratios_np)),
                "p25": float(np.quantile(ratios_np, 0.25)),
                "p75": float(np.quantile(ratios_np, 0.75)),
                "fraction_pass_1.5": float((ratios_np >= 1.5).mean()),
            },
            "duration_samples": {
                "p25": int(np.percentile(dur_np, 25)),
                "p50": int(np.median(dur_np)),
                "p75": int(np.percentile(dur_np, 75)),
                "min": int(dur_np.min()),
                "max": int(dur_np.max()),
            },
        }
    audit["rejection_log"] = {
        "total": sum(sum(v.values()) for v in rejections.values()),
        "by_class_reason": rejections,
    }
    cfg["audit_results"] = audit

    # ---- caveats: list known limitations explicitly so a paper reviewer
    # can find them without code-spelunking. Build conditionally based on
    # what is actually true of this specific dataset.
    caveats = [
        "No independent human validation: ground truth is fully algorithmic.",
    ]
    final_gp = cfg.get("generation_params", {})
    final_det = final_gp.get("detector", {})
    if final_gp.get("inferred"):
        caveats.insert(
            0,
            "generation_params are inferred (see comment) -- not authoritative.",
        )
        caveats.append(
            "Tracking-quality audit was run retroactively (see "
            "audit_tracking.pdf and audit_results) -- the original "
            "generator did not gate on it."
        )
    rpr = float(final_det.get("relaxed_peak_ratio") or 0.0)
    if rpr > 0:
        caveats.append(
            f"relaxed_peak_ratio={rpr} preferentially recovers weak 2um "
            "signals. Re-generation with --relaxed_peak_ratio 0 would "
            "remove this asymmetry but reduce the 2um sample count."
        )
    cfg["caveats"] = caveats

    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", type=str, default="yolo_dataset_v2_fixed2",
        help="Path to the dataset directory.",
    )
    args = p.parse_args()
    dataset = pathlib.Path(args.dataset).resolve()
    if not dataset.is_dir():
        print(f"Missing dataset directory: {dataset}", file=sys.stderr)
        return 1

    print(f"Auditing {dataset.name} ...")
    tracking = measure_tracking(dataset)
    splits = measure_split_counts(dataset)
    rejections = measure_rejection_breakdown(dataset)

    for c in CLASS_NAMES:
        n = len(tracking[c]["ratios"])
        if n == 0:
            print(f"  {c}: 0 events audited")
            continue
        ratios = np.asarray(tracking[c]["ratios"])
        pct = 100.0 * (ratios >= 1.5).mean()
        print(f"  {c}: events={n}  pct_pass(>=1.5)={pct:.1f}%")

    print(f"\nWriting audit_tracking.pdf + .png to {dataset} ...")
    render_audit_figure(tracking, splits, rejections, dataset)

    print(f"Enriching {dataset / 'dataset.yaml'} ...")
    enrich_yaml(dataset / "dataset.yaml", tracking, rejections)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
