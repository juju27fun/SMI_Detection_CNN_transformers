#!/usr/bin/env python3
"""
visualize_boundaries.py — Streamlit app to browse YOLO dataset signal-label pairs
and visually assess detected particle event boundaries.

Usage:
    streamlit run visualize_boundaries.py [-- --dataset ./path/to/yolo_dataset]
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert, find_peaks, peak_widths
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit
import streamlit as st

# ── Configuration ────────────────────────────────────────────────────────────

_default_dataset = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo_dataset")
_dataset_arg = None
for _i, _a in enumerate(sys.argv):
    if _a == "--dataset" and _i + 1 < len(sys.argv):
        _dataset_arg = sys.argv[_i + 1]
        break
DATASET_DIR = os.path.abspath(_dataset_arg) if _dataset_arg else _default_dataset
FS = 2_000_000  # sampling frequency
CLASS_NAMES = {0: "2um", 1: "4um", 2: "10um", 3: "noise"}
CLASS_COLORS = {"2um": "#2ecc71", "4um": "#3498db", "10um": "#e67e22", "noise": "#95a5a6"}

# ── Signal processing (inlined from generate_yolo_dataset.py) ────────────────


def butter_bandpass_filter(data, lowcut, highcut, order, fs):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype="band", analog=False)
    return filtfilt(b, a, data)


def FFT_calc(datos, samplefreq):
    datos = np.asarray(datos, dtype=np.float64)
    fft_result = np.fft.rfft(datos)
    freq_fft = np.fft.rfftfreq(len(datos), 1 / samplefreq)
    amplitude = np.abs(fft_result)
    return amplitude, freq_fft


def gaussian(x, amplitude, mean, stddev):
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * stddev ** 2))


@st.cache_data(show_spinner=False)
def compute_pipeline(signal_bytes, fs=FS):
    """Run the detection pipeline and return intermediate results for visualization.

    Accepts bytes (from signal.tobytes()) so Streamlit can hash the argument.
    """
    signal = np.frombuffer(signal_bytes, dtype=np.float64)
    N = len(signal)
    sig = signal - np.mean(signal)

    # Step 1: Broadband bandpass
    try:
        filtered = butter_bandpass_filter(sig, 7000, 80000, 4, fs)
    except Exception:
        return None
    filtered = filtered - np.mean(filtered)

    # Step 2: FFT -> Doppler peak
    amp_fft, freq_fft = FFT_calc(filtered, fs)
    amp_fft[0] = 0
    doppler_freq = freq_fft[np.argmax(amp_fft)]

    if doppler_freq < 7000 or doppler_freq > 80000:
        return None

    # Step 3: Narrow bandpass
    narrow_low = max(doppler_freq - 7000, 1.0)
    narrow_high = min(doppler_freq + 7000, fs / 2 - 1000)
    if narrow_low >= narrow_high:
        return None
    try:
        narrow_filtered = butter_bandpass_filter(filtered, narrow_low, narrow_high, 4, fs)
    except Exception:
        return None

    # Step 4: Hilbert envelope
    envelope = np.abs(hilbert(narrow_filtered))

    # Step 5: Gaussian fit (v1 visualization)
    x_data = np.arange(N, dtype=np.float64)
    peak_sample = int(np.argmax(envelope))
    initial_guess = [np.max(envelope), float(peak_sample), float(N) / 10.0]

    gauss_curve = None
    threshold_val = None
    try:
        popt, _ = curve_fit(gaussian, x_data, envelope, p0=initial_guess, maxfev=10000)
        amplitude, mean, stddev = popt
        if amplitude > 0 and stddev != 0:
            gauss_curve = gaussian(x_data, amplitude, mean, stddev)
            threshold_val = 0.30 * amplitude
    except Exception:
        pass

    # Step 5b: Smoothed envelope + find_peaks (v2 visualization)
    smooth_window = 200
    smoothed = uniform_filter1d(envelope, size=smooth_window)
    env_max = float(np.max(smoothed))
    peak_indices = np.array([], dtype=int)
    if env_max > 0:
        peak_indices, _ = find_peaks(
            smoothed,
            height=0.15 * env_max,
            distance=800,
            prominence=0.15 * env_max,
            width=50,
        )

    return {
        "filtered": filtered,
        "narrow_filtered": narrow_filtered,
        "envelope": envelope,
        "gauss_curve": gauss_curve,
        "threshold_val": threshold_val,
        "doppler_freq": doppler_freq,
        "smoothed": smoothed,
        "peak_indices": peak_indices,
    }


# ── Data loading helpers ─────────────────────────────────────────────────────


def get_available_splits():
    """Return list of splits that exist in the dataset directory."""
    splits = []
    for s in ["train", "val", "test"]:
        if os.path.isdir(os.path.join(DATASET_DIR, s, "signals")):
            splits.append(s)
    return splits


@st.cache_data(show_spinner=False)
def get_samples_for_split(split, class_filter="all"):
    """Return sorted list of (basename, class_name) for a split."""
    sig_dir = os.path.join(DATASET_DIR, split, "signals")
    if not os.path.isdir(sig_dir):
        return []

    samples = []
    for fname in sorted(os.listdir(sig_dir)):
        if not fname.endswith(".npy"):
            continue
        basename = os.path.splitext(fname)[0]
        # Infer class from filename prefix
        cls = basename.split("_")[0]
        if class_filter != "all" and cls != class_filter:
            continue
        samples.append((basename, cls))
    return samples


def load_signal(split, basename):
    """Load a .npy signal file."""
    path = os.path.join(DATASET_DIR, split, "signals", f"{basename}.npy")
    return np.load(path)


def load_labels(split, basename):
    """Load a .txt label file. Returns list of (class_id, center, width) tuples."""
    path = os.path.join(DATASET_DIR, split, "labels", f"{basename}.txt")
    labels = []
    if not os.path.isfile(path):
        return labels
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 3:
                labels.append((int(parts[0]), float(parts[1]), float(parts[2])))
    return labels


def _label_to_indices(center, width, N):
    """Convert normalized (center, width) to sample indices."""
    left = int(max(0, (center - width / 2) * N))
    right = int(min(N, (center + width / 2) * N))
    return left, right


# ── Plotting ─────────────────────────────────────────────────────────────────


def plot_raw_signal(signal, labels, class_name):
    """Plot 1: Raw signal with boundary shading."""
    N = len(signal)
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(signal, linewidth=0.4, color="#2c3e50", alpha=0.9)

    color = CLASS_COLORS.get(class_name, "#95a5a6")
    if labels:
        for i, (cid, center, width) in enumerate(labels):
            left, right = _label_to_indices(center, width, N)
            ax.axvspan(left, right, alpha=0.25, color=color,
                       label=f"Event {i+1}" if len(labels) > 1 else "Event boundary")
            ax.axvline(left, color=color, linestyle="--", linewidth=0.8, alpha=0.7)
            ax.axvline(right, color=color, linestyle="--", linewidth=0.8, alpha=0.7)
        if len(labels) > 1:
            ax.legend(fontsize=8, loc="upper right")
    else:
        ax.text(0.5, 0.9, "No event (background/noise)", transform=ax.transAxes,
                ha="center", fontsize=10, color="#7f8c8d",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecf0f1", alpha=0.8))

    ax.set_title("Raw Signal", fontsize=11, fontweight="bold")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, N)
    fig.tight_layout()
    return fig


def plot_pipeline(signal, pipeline, labels):
    """Plot 2: Filtered signal, envelope, Gaussian fit, threshold."""
    N = len(signal)
    fig, ax = plt.subplots(figsize=(12, 3.5))

    ax.plot(pipeline["narrow_filtered"], linewidth=0.4, color="#3498db",
            alpha=0.5, label="Narrow-band filtered")
    ax.plot(pipeline["envelope"], linewidth=1.0, color="#e74c3c",
            alpha=0.8, label="Hilbert envelope")

    if pipeline.get("smoothed") is not None:
        ax.plot(pipeline["smoothed"], linewidth=1.2, color="#9b59b6",
                alpha=0.7, label="Smoothed envelope (v2)")

    if pipeline.get("peak_indices") is not None and len(pipeline["peak_indices"]) > 0:
        pks = pipeline["peak_indices"]
        ax.plot(pks, pipeline["smoothed"][pks], "v", color="#e67e22",
                markersize=8, label="find_peaks (v2)")

    if pipeline["gauss_curve"] is not None:
        ax.plot(pipeline["gauss_curve"], linewidth=1.2, color="#2ecc71",
                linestyle="--", label="Gaussian fit (v1)")

    if pipeline["threshold_val"] is not None:
        ax.axhline(pipeline["threshold_val"], color="#f39c12", linestyle=":",
                    linewidth=1.0, alpha=0.8, label="30% threshold")

    # Mark label boundaries
    first_boundary = True
    for cid, center, width in labels:
        left, right = _label_to_indices(center, width, N)
        label = "Label boundary" if first_boundary else None
        ax.axvline(left, color="#8e44ad", linestyle="--", linewidth=1.0,
                    alpha=0.7, label=label)
        ax.axvline(right, color="#8e44ad", linestyle="--", linewidth=1.0,
                    alpha=0.7)
        first_boundary = False

    doppler_khz = pipeline["doppler_freq"] / 1000
    ax.set_title(f"Filtered + Envelope (Doppler peak: {doppler_khz:.1f} kHz)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, N)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_zoomed(signal, labels, class_name):
    """Plot 3: Zoomed view centered on boundary region(s).

    For wide-spread doublets (span > 60% of signal), shows individual
    per-event zoom panels instead of one useless full-signal view.
    """
    N = len(signal)
    if not labels:
        return None

    # Compute per-event indices
    events = []
    for cid, center, width in labels:
        left, right = _label_to_indices(center, width, N)
        events.append((left, right))

    region_left = min(l for l, r in events)
    region_right = max(r for l, r in events)
    region_span = (region_right - region_left) / N

    color = CLASS_COLORS.get(class_name, "#95a5a6")

    # For wide doublets, show per-event subplots
    if len(events) > 1 and region_span > 0.60:
        fig, axes = plt.subplots(1, len(events), figsize=(12, 3))
        if len(events) == 1:
            axes = [axes]
        for i, (left, right) in enumerate(events):
            ax = axes[i]
            event_width = right - left
            padding = max(int(0.20 * event_width), 50)
            zoom_left = max(0, left - padding)
            zoom_right = min(N, right + padding)
            x = np.arange(zoom_left, zoom_right)
            ax.plot(x, signal[zoom_left:zoom_right], linewidth=0.6, color="#2c3e50")
            ax.axvspan(left, right, alpha=0.2, color=color)
            ax.axvline(left, color=color, linestyle="--", linewidth=1.0, alpha=0.8)
            ax.axvline(right, color=color, linestyle="--", linewidth=1.0, alpha=0.8)
            ax.set_title(f"Event {i+1}", fontsize=10)
            ax.set_xlabel("Sample index")
            if i == 0:
                ax.set_ylabel("Amplitude")
            ax.set_xlim(zoom_left, zoom_right)
        fig.suptitle("Zoomed Boundary Regions (per event)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        return fig

    # Single event or closely-spaced doublet: zoom to combined region
    region_width = region_right - region_left
    padding = max(int(0.20 * region_width), 50)
    zoom_left = max(0, region_left - padding)
    zoom_right = min(N, region_right + padding)

    fig, ax = plt.subplots(figsize=(12, 3))
    x = np.arange(zoom_left, zoom_right)
    ax.plot(x, signal[zoom_left:zoom_right], linewidth=0.6, color="#2c3e50")

    for i, (left, right) in enumerate(events):
        ax.axvspan(left, right, alpha=0.2, color=color)
        ax.axvline(left, color=color, linestyle="--", linewidth=1.0, alpha=0.8)
        ax.axvline(right, color=color, linestyle="--", linewidth=1.0, alpha=0.8)

    ax.set_title("Zoomed Boundary Region", fontsize=11, fontweight="bold")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(zoom_left, zoom_right)
    fig.tight_layout()
    return fig


# ── Streamlit app ────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="YOLO Boundary Viewer", layout="wide")
    st.title("YOLO Dataset — Boundary Visualization")

    # ── Sidebar controls ─────────────────────────────────────────────────
    st.sidebar.header("Navigation")

    available_splits = get_available_splits()
    if not available_splits:
        st.error(f"No dataset found at `{DATASET_DIR}`. "
                 "Run `generate_yolo_dataset.py` first.")
        return

    split = st.sidebar.selectbox("Split", available_splits)

    class_options = ["all", "2um", "4um", "10um", "noise"]
    class_filter = st.sidebar.selectbox("Class filter", class_options)

    samples = get_samples_for_split(split, class_filter)
    if not samples:
        st.warning(f"No samples found for split=`{split}`, class=`{class_filter}`.")
        return

    n_samples = len(samples)
    st.sidebar.markdown(f"**{n_samples}** samples")

    # ── Index navigation (single source of truth: session_state.sample_idx) ──
    if "sample_idx" not in st.session_state:
        st.session_state.sample_idx = 0

    # Reset index when split or filter changes
    state_key = f"{split}_{class_filter}"
    if st.session_state.get("_nav_key") != state_key:
        st.session_state.sample_idx = 0
        st.session_state._nav_key = state_key

    # Clamp (safety net for dataset changes)
    if st.session_state.sample_idx >= n_samples:
        st.session_state.sample_idx = 0

    col_prev, col_next = st.sidebar.columns(2)
    if col_prev.button("Prev", use_container_width=True):
        st.session_state.sample_idx = max(0, st.session_state.sample_idx - 1)
        st.rerun()
    if col_next.button("Next", use_container_width=True):
        st.session_state.sample_idx = min(n_samples - 1, st.session_state.sample_idx + 1)
        st.rerun()

    def _on_slider_change():
        st.session_state.sample_idx = st.session_state._slider_val

    st.sidebar.slider("Sample index", 0, n_samples - 1,
                       value=st.session_state.sample_idx,
                       key="_slider_val",
                       on_change=_on_slider_change)

    show_pipeline = st.sidebar.toggle("Show processing pipeline", value=True)

    idx = st.session_state.sample_idx

    # ── Load data ────────────────────────────────────────────────────────
    basename, class_name = samples[idx]
    try:
        signal = load_signal(split, basename)
    except Exception as e:
        st.error(f"Failed to load signal `{basename}.npy`: {e}")
        return
    labels = load_labels(split, basename)
    N = len(signal)

    # ── Info box ─────────────────────────────────────────────────────────
    st.markdown(f"### `{basename}` &nbsp; — &nbsp; **{class_name}** &nbsp; ({split})")

    if labels:
        info_parts = []
        for i, (cid, center, width) in enumerate(labels):
            left_idx, right_idx = _label_to_indices(center, width, N)
            boundary_pct = width * 100
            info_parts.append(
                f"**Event {i+1}**: class={cid} ({CLASS_NAMES.get(cid, '?')}), "
                f"center={center:.4f}, width={width:.4f} "
                f"| samples [{left_idx} .. {right_idx}] "
                f"| {boundary_pct:.1f}% of signal"
            )
        label_text = "  \n".join(info_parts)
    else:
        label_text = "No events (empty label file)"

    with st.expander("Label details", expanded=True):
        st.markdown(label_text)
        # Show raw label file content
        label_path = os.path.join(DATASET_DIR, split, "labels", f"{basename}.txt")
        if os.path.isfile(label_path):
            with open(label_path) as f:
                raw = f.read().strip()
            st.code(raw if raw else "(empty)", language="text")

    # ── Plot 1: Raw signal ───────────────────────────────────────────────
    fig1 = plot_raw_signal(signal, labels, class_name)
    st.pyplot(fig1)
    plt.close(fig1)

    # ── Plot 2: Pipeline (optional) ──────────────────────────────────────
    if show_pipeline and class_name != "noise":
        pipeline = compute_pipeline(signal.tobytes())
        if pipeline is not None:
            fig2 = plot_pipeline(signal, pipeline, labels)
            st.pyplot(fig2)
            plt.close(fig2)
        else:
            st.info("Pipeline computation failed for this signal "
                    "(filter or FFT issue).")

    # ── Plot 3: Zoomed boundary ──────────────────────────────────────────
    if labels:
        fig3 = plot_zoomed(signal, labels, class_name)
        if fig3 is not None:
            st.pyplot(fig3)
            plt.close(fig3)


if __name__ == "__main__":
    main()
