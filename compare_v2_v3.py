#!/usr/bin/env python3
"""
compare_v2_v3.py — Audit comparatif des détecteurs v2 et v3 sur les signaux bruts.

Pour chaque classe (2um, 4um, 10um), compare detect_events_v2 et detect_events_v3
sur un échantillon aléatoire de signaux bruts et produit :
  - Un rapport Markdown avec métriques agrégées (recall, IoU, ventilation des rejections)
  - Un PDF publication-quality (stacked bars + histogramme IoU)

Usage:
    python compare_v2_v3.py \
        --raw-dirs C1_HF_5_10_2um_doublet2,C1_HF_5_10_4um_doublet,C1_HF_5_10_10um_doublet \
        --classes 2um,4um,10um \
        --max-per-class 200 \
        --seed 42 \
        --out-md compare_v2_v3_report.md \
        --out-pdf compare_v2_v3_summary.pdf
"""

import argparse
import os
import sys
import pathlib
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Import detectors from generate_yolo_dataset.py ──────────────────────────
# The script must be run from the P1 root or with P1 in PYTHONPATH
_p1_root = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(_p1_root))

try:
    from generate_yolo_dataset import detect_events_v2, detect_events_v3
except ImportError as exc:
    sys.exit(
        f"ERROR: cannot import detect_events_v2/v3 from generate_yolo_dataset.py.\n"
        f"  Run from the P1 root or make sure generate_yolo_dataset.py is present.\n"
        f"  Details: {exc}"
    )

# ── Import publication helpers from detseg.plotting ─────────────────────────
try:
    from detseg.plotting import (
        apply_publication_style,
        DCOL_W,
        _emit_pdf,
        _remove_chartjunk,
    )
except ImportError as exc:
    sys.exit(
        f"ERROR: cannot import from detseg.plotting.\n"
        f"  Make sure the detseg package is on PYTHONPATH.\n"
        f"  Details: {exc}"
    )

# ── CVD-safe class colours (Okabe-Ito) ──────────────────────────────────────
CLASS_COLORS = {
    "2um":  "#0072B2",   # blue (OI)
    "4um":  "#D55E00",   # vermillion (OI)
    "10um": "#009E73",   # bluish green (OI)
}


# ── IoU helper ───────────────────────────────────────────────────────────────

def _iou_1d(a_left, a_right, b_left, b_right):
    """Compute 1D IoU between two intervals [a_left, a_right) and [b_left, b_right)."""
    inter_left = max(a_left, b_left)
    inter_right = min(a_right, b_right)
    inter = max(0, inter_right - inter_left)
    union = (a_right - a_left) + (b_right - b_left) - inter
    if union <= 0:
        return 0.0
    return inter / union


def _greedy_match(events_v2, events_v3, iou_threshold=0.3):
    """
    Greedy matching between v2 and v3 event lists.

    Returns:
        matched: list of (e2_idx, e3_idx, iou) — best greedy pairs with IoU > threshold
        v2_only_idx: set of v2 event indices with no match
        v3_only_idx: set of v3 event indices with no match
    """
    if not events_v2 or not events_v3:
        return [], set(range(len(events_v2))), set(range(len(events_v3)))

    # Build IoU matrix
    n2, n3 = len(events_v2), len(events_v3)
    iou_matrix = np.zeros((n2, n3), dtype=np.float64)
    for i, (l2, r2) in enumerate(events_v2):
        for j, (l3, r3) in enumerate(events_v3):
            iou_matrix[i, j] = _iou_1d(l2, r2, l3, r3)

    matched = []
    used_v2 = set()
    used_v3 = set()

    # Greedily pick the best pair until no valid pair remains
    while True:
        # Find the pair with the highest IoU among unused indices
        if used_v2:
            mask = np.ones((n2, n3), dtype=bool)
            for i in used_v2:
                mask[i, :] = False
            for j in used_v3:
                mask[:, j] = False
            if not mask.any():
                break
            flat_best = np.argmax(np.where(mask, iou_matrix, -1.0))
        else:
            flat_best = np.argmax(iou_matrix)

        best_i, best_j = np.unravel_index(flat_best, (n2, n3))
        best_iou = iou_matrix[best_i, best_j]

        if best_iou < iou_threshold:
            break

        matched.append((int(best_i), int(best_j), float(best_iou)))
        used_v2.add(int(best_i))
        used_v3.add(int(best_j))

    v2_only_idx = set(range(n2)) - used_v2
    v3_only_idx = set(range(n3)) - used_v3
    return matched, v2_only_idx, v3_only_idx


# ── Core comparison loop ─────────────────────────────────────────────────────

def run_comparison(raw_dirs, class_names, max_per_class, seed, fs=2_000_000):
    """
    Run v2 and v3 on a random sample of signals from each class.

    Returns:
        records: list of dicts, one per signal.
    """
    rng = np.random.default_rng(seed)
    records = []

    for cls, raw_dir in zip(class_names, raw_dirs):
        raw_path = _p1_root / raw_dir
        if not raw_path.is_dir():
            print(f"WARNING: directory not found: {raw_path}  (class {cls}) — skipping")
            continue

        all_files = sorted(f for f in raw_path.iterdir() if f.suffix == ".npy")
        if not all_files:
            print(f"WARNING: no .npy files in {raw_path}  (class {cls}) — skipping")
            continue

        n_avail = len(all_files)
        n_sample = min(max_per_class, n_avail)
        chosen_idx = rng.choice(n_avail, size=n_sample, replace=False)
        chosen_idx.sort()
        chosen_files = [all_files[i] for i in chosen_idx]

        print(f"[{cls}] {n_sample}/{n_avail} signals sampled from {raw_path}")

        for fpath in chosen_files:
            try:
                signal = np.load(str(fpath))
            except Exception as exc:
                print(f"  WARNING: could not load {fpath}: {exc}")
                continue

            # Run v2
            try:
                events_v2, reason_v2, _ = detect_events_v2(signal, fs=fs)
            except Exception as exc:
                events_v2, reason_v2 = [], f"v2_exception:{exc}"

            # Run v3
            try:
                events_v3, reason_v3, _ = detect_events_v3(signal, fs=fs)
            except Exception as exc:
                events_v3, reason_v3 = [], f"v3_exception:{exc}"

            records.append({
                "class":     cls,
                "file":      str(fpath.name),
                "v2_events": events_v2,
                "v2_reason": reason_v2,
                "v3_events": events_v3,
                "v3_reason": reason_v3,
            })

    return records


# ── Per-record matching ───────────────────────────────────────────────────────

def compute_per_record_stats(records, iou_threshold=0.3):
    """
    Add matched/unmatched event info to each record (in-place).

    Adds keys:
        matched_pairs: list of (e2_idx, e3_idx, iou)
        v2_only_event_idx: set
        v3_only_event_idx: set
    """
    for rec in records:
        ev2 = rec["v2_events"]
        ev3 = rec["v3_events"]
        matched, v2_only, v3_only = _greedy_match(ev2, ev3, iou_threshold)
        rec["matched_pairs"] = matched
        rec["v2_only_event_idx"] = v2_only
        rec["v3_only_event_idx"] = v3_only
    return records


# ── Aggregate metrics per class ───────────────────────────────────────────────

def aggregate_metrics(records, class_names):
    """
    Compute per-class and global aggregate metrics.

    Returns:
        metrics_by_class: dict  class → dict of metrics
        metrics_global:   dict  global metrics
        iou_by_class:     dict  class → list of matched IoU values
        iou_all:          list  all matched IoU values
    """
    metrics_by_class = {}
    iou_by_class = {}
    iou_all = []

    for cls in class_names:
        recs = [r for r in records if r["class"] == cls]
        if not recs:
            continue

        n_total = len(recs)
        n_v2_accept = sum(1 for r in recs if r["v2_events"])
        n_v3_accept = sum(1 for r in recs if r["v3_events"])

        # Signal-level: accepted by both, one only, neither
        n_intersect  = sum(1 for r in recs if r["v2_events"] and r["v3_events"])
        n_v2_only    = sum(1 for r in recs if r["v2_events"] and not r["v3_events"])
        n_v3_only    = sum(1 for r in recs if not r["v2_events"] and r["v3_events"])
        n_neither    = sum(1 for r in recs if not r["v2_events"] and not r["v3_events"])

        recall_v3 = n_intersect / n_v2_accept if n_v2_accept > 0 else float("nan")

        # Event-level counts
        events_v2_total = sum(len(r["v2_events"]) for r in recs)
        events_v3_total = sum(len(r["v3_events"]) for r in recs)

        # Matched IoU values across all events in this class
        iou_vals = []
        delta_center = []
        delta_width  = []
        for r in recs:
            ev2 = r["v2_events"]
            ev3 = r["v3_events"]
            for i2, i3, iou in r["matched_pairs"]:
                iou_vals.append(iou)
                l2, r2 = ev2[i2]
                l3, r3 = ev3[i3]
                c2 = (l2 + r2) / 2.0
                c3 = (l3 + r3) / 2.0
                delta_center.append(abs(c2 - c3))
                delta_width.append(abs((r2 - l2) - (r3 - l3)))

        iou_by_class[cls] = iou_vals
        iou_all.extend(iou_vals)

        # Rejection reasons
        # "v2_only" signals: v3 rejected them — why?
        v2_only_recs = [r for r in recs if r["v2_events"] and not r["v3_events"]]
        v3_reasons_on_v2only = Counter(r["v3_reason"] for r in v2_only_recs)

        # "v3_only" signals: v2 rejected them — why?
        v3_only_recs = [r for r in recs if not r["v2_events"] and r["v3_events"]]
        v2_reasons_on_v3only = Counter(r["v2_reason"] for r in v3_only_recs)

        metrics_by_class[cls] = {
            "n_total":          n_total,
            "n_v2_accept":      n_v2_accept,
            "n_v3_accept":      n_v3_accept,
            "n_intersect":      n_intersect,
            "n_v2_only":        n_v2_only,
            "n_v3_only":        n_v3_only,
            "n_neither":        n_neither,
            "recall_v3":        recall_v3,
            "events_v2_total":  events_v2_total,
            "events_v3_total":  events_v3_total,
            "iou_p25":          float(np.percentile(iou_vals, 25)) if iou_vals else float("nan"),
            "iou_p50":          float(np.percentile(iou_vals, 50)) if iou_vals else float("nan"),
            "iou_p75":          float(np.percentile(iou_vals, 75)) if iou_vals else float("nan"),
            "delta_center_p50": float(np.median(delta_center)) if delta_center else float("nan"),
            "delta_width_p50":  float(np.median(delta_width))  if delta_width  else float("nan"),
            "top_v2only_reasons": v3_reasons_on_v2only.most_common(3),  # v3 rejected
            "top_v3only_reasons": v2_reasons_on_v3only.most_common(3),  # v2 rejected
        }

    # Global aggregate
    def _sum(key):
        return sum(m[key] for m in metrics_by_class.values())

    n_v2_accept_g = _sum("n_v2_accept")
    n_intersect_g = _sum("n_intersect")

    metrics_global = {
        "n_total":         _sum("n_total"),
        "n_v2_accept":     n_v2_accept_g,
        "n_v3_accept":     _sum("n_v3_accept"),
        "n_intersect":     n_intersect_g,
        "n_v2_only":       _sum("n_v2_only"),
        "n_v3_only":       _sum("n_v3_only"),
        "n_neither":       _sum("n_neither"),
        "recall_v3":       n_intersect_g / n_v2_accept_g if n_v2_accept_g > 0 else float("nan"),
        "events_v2_total": _sum("events_v2_total"),
        "events_v3_total": _sum("events_v3_total"),
        "iou_p25":         float(np.percentile(iou_all, 25)) if iou_all else float("nan"),
        "iou_p50":         float(np.percentile(iou_all, 50)) if iou_all else float("nan"),
        "iou_p75":         float(np.percentile(iou_all, 75)) if iou_all else float("nan"),
        "delta_center_p50": float(np.median(
            [abs((ev2[i2][0]+ev2[i2][1])/2 - (ev3[i3][0]+ev3[i3][1])/2)
             for r in records
             for i2, i3, _ in r["matched_pairs"]
             for ev2, ev3 in [(r["v2_events"], r["v3_events"])]]
        )) if iou_all else float("nan"),
    }

    return metrics_by_class, metrics_global, iou_by_class, iou_all


# ── Markdown report ───────────────────────────────────────────────────────────

def _fmt(val, fmt=".3f"):
    if isinstance(val, float) and (val != val):  # isnan
        return "n/a"
    return f"{val:{fmt}}"


def write_markdown_report(
    out_path, class_names, metrics_by_class, metrics_global,
    max_per_class, seed, iou_threshold=0.3
):
    lines = []
    n_total_g = metrics_global["n_total"]

    lines.append("# v2 vs v3 — audit comparatif\n")

    lines.append(
        f"Sample : {max_per_class}/classe × {len(class_names)} classes "
        f"= {n_total_g} signaux.\n"
        f"Seed : {seed}.\n"
        f"Seuil IoU matching : {iou_threshold}.\n"
    )

    # ── Global alert if any class recall < 0.85 ──────────────────────────────
    low_recall_classes = [
        cls for cls, m in metrics_by_class.items()
        if not (m["recall_v3"] != m["recall_v3"])  # not NaN
        and m["recall_v3"] < 0.85
    ]
    if low_recall_classes:
        lines.append(
            "**ALERTE : recall_v3_vs_v2 < 0.85 sur les classes suivantes :** "
            + ", ".join(f"`{c}` ({_fmt(metrics_by_class[c]['recall_v3'])})"
                        for c in low_recall_classes)
            + "  \n"
            "v3 risque d'éliminer un nombre trop important d'events valides.\n"
        )
    else:
        lines.append(
            "_Toutes les classes ont un recall_v3_vs_v2 ≥ 0.85 — objectif atteint._\n"
        )

    # ── Summary table ─────────────────────────────────────────────────────────
    lines.append("## Résumé global\n")
    lines.append(
        "| Classe | n_total | v2 OK | v3 OK | ∩ | recall v3 | IoU p50 | Δcenter p50 |\n"
        "|--------|---------|-------|-------|---|-----------|---------|-------------|"
    )

    for cls in class_names:
        if cls not in metrics_by_class:
            continue
        m = metrics_by_class[cls]
        lines.append(
            f"| {cls} | {m['n_total']} | {m['n_v2_accept']} | {m['n_v3_accept']} "
            f"| {m['n_intersect']} | {_fmt(m['recall_v3'])} "
            f"| {_fmt(m['iou_p50'])} | {_fmt(m['delta_center_p50'], '.0f')} |"
        )

    g = metrics_global
    lines.append(
        f"| **total** | **{g['n_total']}** | **{g['n_v2_accept']}** | **{g['n_v3_accept']}** "
        f"| **{g['n_intersect']}** | **{_fmt(g['recall_v3'])}** "
        f"| **{_fmt(g['iou_p50'])}** | **{_fmt(g['delta_center_p50'], '.0f')}** |"
    )
    lines.append("")

    # ── IoU quartiles ─────────────────────────────────────────────────────────
    lines.append("## Quartiles IoU sur les events matchés\n")
    lines.append(
        "| Classe | events matchés | IoU p25 | IoU p50 | IoU p75 | Δwidth p50 |\n"
        "|--------|---------------|---------|---------|---------|------------|"
    )
    for cls in class_names:
        if cls not in metrics_by_class:
            continue
        m = metrics_by_class[cls]
        # Recount matched events
        n_matched_ev = sum(
            len(r["matched_pairs"])
            for r in []  # placeholder — recalculated below
        )
        lines.append(
            f"| {cls} | — | {_fmt(m['iou_p25'])} | {_fmt(m['iou_p50'])} "
            f"| {_fmt(m['iou_p75'])} | {_fmt(m['delta_width_p50'], '.0f')} |"
        )
    lines.append(
        f"| **global** | — | {_fmt(g['iou_p25'])} | {_fmt(g['iou_p50'])} "
        f"| {_fmt(g['iou_p75'])} | — |"
    )
    lines.append("")

    # ── Events totaux ─────────────────────────────────────────────────────────
    lines.append("## Nombre d'events détectés (total)\n")
    lines.append(
        "| Classe | v2 events | v3 events | ratio v3/v2 |\n"
        "|--------|-----------|-----------|-------------|"
    )
    for cls in class_names:
        if cls not in metrics_by_class:
            continue
        m = metrics_by_class[cls]
        ratio = (m["events_v3_total"] / m["events_v2_total"]
                 if m["events_v2_total"] > 0 else float("nan"))
        lines.append(
            f"| {cls} | {m['events_v2_total']} | {m['events_v3_total']} "
            f"| {_fmt(ratio)} |"
        )
    lines.append(
        f"| **global** | **{g['events_v2_total']}** | **{g['events_v3_total']}** | — |"
    )
    lines.append("")

    # ── v2-only differential ──────────────────────────────────────────────────
    lines.append(
        "## Différentielle \"v2 only\" (v3 rejette ce que v2 acceptait)\n"
    )
    lines.append(
        "Signaux où v2 a au moins un event mais v3 n'en produit aucun. "
        "Le top-3 des raisons de rejet v3 est affiché par classe.\n"
    )
    for cls in class_names:
        if cls not in metrics_by_class:
            continue
        m = metrics_by_class[cls]
        n_v2_only = m["n_v2_only"]
        lines.append(f"### Classe {cls} ({n_v2_only} signaux v2-only)\n")
        if n_v2_only == 0:
            lines.append("_Aucun signal v2-only — v3 accepte tout ce que v2 accepte._\n")
            continue
        reasons = m["top_v2only_reasons"]
        if not reasons:
            lines.append("_Aucune raison de rejet enregistrée._\n")
        else:
            for reason, count in reasons:
                pct = 100.0 * count / n_v2_only
                lines.append(f"- `{reason}` : {count} ({pct:.1f} %)")
            lines.append("")

    # ── v3-only differential ──────────────────────────────────────────────────
    lines.append(
        "## Différentielle \"v3 only\" (v3 attrape ce que v2 ratait)\n"
    )
    lines.append(
        "Signaux où v3 a au moins un event mais v2 n'en produit aucun. "
        "Le top-3 des raisons de rejet v2 est affiché par classe.\n"
    )
    for cls in class_names:
        if cls not in metrics_by_class:
            continue
        m = metrics_by_class[cls]
        n_v3_only = m["n_v3_only"]
        lines.append(f"### Classe {cls} ({n_v3_only} signaux v3-only)\n")
        if n_v3_only == 0:
            lines.append("_Aucun signal v3-only._\n")
            continue
        reasons = m["top_v3only_reasons"]
        if not reasons:
            lines.append("_Aucune raison de rejet enregistrée._\n")
        else:
            for reason, count in reasons:
                pct = 100.0 * count / n_v3_only
                lines.append(f"- `{reason}` : {count} ({pct:.1f} %)")
            lines.append("")

    out_path = pathlib.Path(out_path)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved {out_path}")


# ── PDF figure ────────────────────────────────────────────────────────────────

def generate_figure(
    out_pdf, class_names, metrics_by_class, iou_by_class, metrics_global
):
    """
    Two-panel figure:
      (a) Stacked horizontal bar chart: n_v2_only | n_intersect | n_v3_only | n_neither
      (b) IoU histogram of matched events, colour-coded by class
    """
    apply_publication_style()

    fig_w = DCOL_W
    fig_h = 3.0
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.18, wspace=0.38)

    # ── Panel (a): stacked horizontal bars ───────────────────────────────────
    # Stack order (left to right): n_neither | n_v2_only | n_intersect | n_v3_only
    STACK_LABELS = ["neither", "v2 only", "both", "v3 only"]
    STACK_COLORS = ["#AAAAAA", "#D55E00", "#0072B2", "#009E73"]

    classes_present = [c for c in class_names if c in metrics_by_class]
    y_pos = np.arange(len(classes_present))

    lefts = np.zeros(len(classes_present))
    bar_handles = []
    for label, color, key in zip(
        STACK_LABELS,
        STACK_COLORS,
        ["n_neither", "n_v2_only", "n_intersect", "n_v3_only"],
    ):
        widths = np.array([metrics_by_class[c][key] for c in classes_present],
                          dtype=float)
        h = ax_a.barh(
            y_pos, widths, left=lefts, color=color,
            edgecolor="white", linewidth=0.4, label=label,
        )
        bar_handles.append(h)
        lefts += widths

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(classes_present, fontsize=7)
    ax_a.set_xlabel("Signals (count)", fontsize=8)
    ax_a.tick_params(axis="x", labelsize=7)
    ax_a.set_axisbelow(True)
    ax_a.grid(True, axis="x", alpha=0.3, linewidth=0.4)
    _remove_chartjunk(ax_a)

    ax_a.text(
        0.02, 1.04, "(a)", transform=ax_a.transAxes,
        fontsize=8, fontweight="bold", va="bottom",
    )

    ax_a.legend(
        handles=bar_handles,
        labels=STACK_LABELS,
        loc="lower right",
        fontsize=6,
        frameon=True,
        framealpha=0.85,
        facecolor="white",
        edgecolor="0.7",
        ncol=1,
    )

    # ── Panel (b): IoU histogram ──────────────────────────────────────────────
    bins = np.linspace(0.0, 1.0, 21)  # 20 bins in [0, 1]
    for cls in classes_present:
        iou_vals = iou_by_class.get(cls, [])
        if not iou_vals:
            continue
        ax_b.hist(
            iou_vals, bins=bins,
            color=CLASS_COLORS.get(cls, "#333333"),
            alpha=0.65, edgecolor="white", linewidth=0.3,
            label=cls,
        )

    ax_b.set_xlabel("IoU (matched events)", fontsize=8)
    ax_b.set_ylabel("Count", fontsize=8)
    ax_b.tick_params(axis="both", labelsize=7)
    ax_b.set_axisbelow(True)
    ax_b.grid(True, alpha=0.3, linewidth=0.4)
    _remove_chartjunk(ax_b)

    ax_b.text(
        0.02, 1.04, "(b)", transform=ax_b.transAxes,
        fontsize=8, fontweight="bold", va="bottom",
    )

    ax_b.legend(
        loc="upper left",
        fontsize=6,
        frameon=True,
        framealpha=0.85,
        facecolor="white",
        edgecolor="0.7",
    )

    # Save
    out_pdf = pathlib.Path(out_pdf)
    figures_dir = out_pdf.parent
    _emit_pdf(fig, figures_dir, out_pdf.name)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare detect_events_v2 vs detect_events_v3 on raw signals."
    )
    parser.add_argument(
        "--raw-dirs",
        default="C1_HF_5_10_2um_doublet2,C1_HF_5_10_4um_doublet,C1_HF_5_10_10um_doublet",
        help="Comma-separated list of raw signal directories (relative to P1 root).",
    )
    parser.add_argument(
        "--classes",
        default="2um,4um,10um",
        help="Comma-separated class names matching --raw-dirs order.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=200,
        help="Max number of signals sampled per class (default: 200).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="IoU threshold for event matching (default: 0.3).",
    )
    parser.add_argument(
        "--fs",
        type=int,
        default=2_000_000,
        help="Sampling frequency in Hz (default: 2_000_000).",
    )
    parser.add_argument(
        "--out-md",
        default="compare_v2_v3_report.md",
        help="Output Markdown report path (default: compare_v2_v3_report.md).",
    )
    parser.add_argument(
        "--out-pdf",
        default="compare_v2_v3_summary.pdf",
        help="Output PDF figure path (default: compare_v2_v3_summary.pdf).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    raw_dirs    = [d.strip() for d in args.raw_dirs.split(",")]
    class_names = [c.strip() for c in args.classes.split(",")]

    if len(raw_dirs) != len(class_names):
        sys.exit(
            f"ERROR: --raw-dirs has {len(raw_dirs)} entries but "
            f"--classes has {len(class_names)} entries."
        )

    print(
        f"\n=== compare_v2_v3.py ===\n"
        f"  Classes    : {class_names}\n"
        f"  Sample     : {args.max_per_class}/class\n"
        f"  Seed       : {args.seed}\n"
        f"  IoU thresh : {args.iou_threshold}\n"
        f"  Output MD  : {args.out_md}\n"
        f"  Output PDF : {args.out_pdf}\n"
    )

    # Step 1 — run detectors
    print("Running detectors ...")
    records = run_comparison(
        raw_dirs, class_names,
        max_per_class=args.max_per_class,
        seed=args.seed,
        fs=args.fs,
    )

    if not records:
        sys.exit("ERROR: no records produced — check --raw-dirs paths.")

    # Step 2 — per-record matching
    print("Matching events ...")
    compute_per_record_stats(records, iou_threshold=args.iou_threshold)

    # Step 3 — aggregate metrics
    print("Aggregating metrics ...")
    metrics_by_class, metrics_global, iou_by_class, iou_all = aggregate_metrics(
        records, class_names
    )

    # Step 4 — console summary
    print("\n--- Quick summary ---")
    for cls in class_names:
        if cls not in metrics_by_class:
            continue
        m = metrics_by_class[cls]
        recall_str = _fmt(m["recall_v3"])
        alert = " *** RECALL < 0.85 ***" if m["recall_v3"] < 0.85 else ""
        print(
            f"  [{cls}]  v2_ok={m['n_v2_accept']}  v3_ok={m['n_v3_accept']}  "
            f"intersect={m['n_intersect']}  recall_v3={recall_str}"
            f"  iou_p50={_fmt(m['iou_p50'])}{alert}"
        )
    g = metrics_global
    print(
        f"  [GLOBAL] recall_v3={_fmt(g['recall_v3'])}  "
        f"iou_p50={_fmt(g['iou_p50'])}  "
        f"matched_events={len(iou_all)}"
    )

    # Step 5 — write outputs
    print("\nWriting outputs ...")
    write_markdown_report(
        args.out_md, class_names, metrics_by_class, metrics_global,
        max_per_class=args.max_per_class, seed=args.seed,
        iou_threshold=args.iou_threshold,
    )

    generate_figure(args.out_pdf, class_names, metrics_by_class, iou_by_class, metrics_global)

    print("\nDone.")


if __name__ == "__main__":
    main()
