#!/usr/bin/env python3
"""
generate_yolo_dataset.py — Create a 1D YOLO-style dataset for particle event detection.

For each particle signal (.npy), detects event boundaries using:
  1. Bandpass filter (7–80 kHz)
  2. FFT → Doppler peak frequency
  3. Narrow bandpass around Doppler peak (±7 kHz)
  4. Hilbert envelope
  5. Gaussian fit → boundary at 30% amplitude threshold

Output: YOLO-formatted dataset with signals/ and labels/ directories.
"""

import argparse
import csv
import os
import numpy as np
from scipy.signal import butter, filtfilt, hilbert, find_peaks, peak_widths, spectrogram
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit
from sklearn.model_selection import train_test_split
import yaml


# ── Signal processing (from Support_Functions.py) ───────────────────────────

def FFT_calc(datos, samplefreq):
    datos = np.asarray(datos, dtype=np.float64)
    fft_result = np.fft.rfft(datos)
    freq_fft = np.fft.rfftfreq(len(datos), 1 / samplefreq)
    amplitude = np.abs(fft_result)
    return amplitude, freq_fft


def butter_bandpass_filter(data, lowcut, highcut, order, fs):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype="band", analog=False)
    return filtfilt(b, a, data)


def gaussian(x, amplitude, mean, stddev):
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * stddev**2))


# ── Event detection ─────────────────────────────────────────────────────────

def detect_events_v1(signal, fs=2_000_000, filter_order=4,
                  low_freq=7000, high_freq=80000,
                  narrow_bw=7000, threshold_frac=0.30,
                  peak_ratio=1.5,
                  gaussian_stddev_divisor=10.0,
                  gaussian_maxfev=10000):
    """
    Detect particle event boundaries in a 1D signal.

    Pipeline (adapted from TAB_1_Signal_Analysis.py):
      1. Broadband bandpass → FFT → find Doppler peak
      2. Narrow bandpass around Doppler peak (±narrow_bw)
      3. Hilbert envelope of narrow-filtered signal
      4. Gaussian fit → boundary at threshold_frac of amplitude

    Returns:
        events: list of (left_idx, right_idx) tuples
        reason: rejection reason string (empty if accepted)
        doublet_fit_failed: True if secondary Gaussian fit failed
    """
    N = len(signal)
    nyquist = fs / 2

    # Step 1: Remove DC offset + broadband bandpass
    sig = signal - np.mean(signal)
    try:
        filtered = butter_bandpass_filter(sig, low_freq, high_freq, filter_order, fs)
    except Exception:
        return [], "broadband_filter_failed", False
    filtered = filtered - np.mean(filtered)

    # Step 2: FFT → Doppler peak frequency
    amp_fft, freq_fft = FFT_calc(filtered, fs)
    amp_fft[0] = 0  # ignore DC
    doppler_freq = freq_fft[np.argmax(amp_fft)]

    if doppler_freq < low_freq or doppler_freq > high_freq:
        return [], "doppler_outside_band", False

    # Step 3: Narrow bandpass around Doppler peak (±narrow_bw)
    narrow_low = max(doppler_freq - narrow_bw, 1.0)
    narrow_high = min(doppler_freq + narrow_bw, nyquist - 1000)
    if narrow_low >= narrow_high:
        return [], "narrow_band_invalid", False
    try:
        narrow_filtered = butter_bandpass_filter(
            filtered, narrow_low, narrow_high, filter_order, fs)
    except Exception:
        return [], "narrow_bandpass_failed", False

    # Step 4: Hilbert envelope of narrow-filtered signal
    envelope = np.abs(hilbert(narrow_filtered))

    # Step 5: Gaussian fit
    x_data = np.arange(N, dtype=np.float64)
    peak_sample = int(np.argmax(envelope))
    initial_guess = [np.max(envelope), float(peak_sample),
                     float(N) / gaussian_stddev_divisor]

    try:
        popt, _ = curve_fit(gaussian, x_data, envelope,
                            p0=initial_guess, maxfev=gaussian_maxfev)
        amplitude, mean, stddev = popt
    except Exception:
        return [], "gaussian_fit_failed", False

    if amplitude <= 0 or stddev == 0:
        return [], "invalid_gaussian_params", False

    # Quality: Gaussian peak must be clearly above edge values (relative check)
    y_curve = gaussian(x_data, amplitude, mean, stddev)
    peak_val = np.max(y_curve)
    edge_val = max(y_curve[0], y_curve[-1])
    if edge_val > 0 and peak_val / edge_val < peak_ratio:
        return [], "peak_not_localized", False
    # Also reject if Gaussian stddev implies no localized event
    if abs(stddev) > 0.25 * N:
        return [], "gaussian_too_broad", False

    # Step 6: Boundary at threshold_frac of amplitude
    events, reason = _extract_boundary(y_curve, amplitude, threshold_frac, N)
    if not events:
        return [], reason, False

    # Doublet detection: check residual for a second peak
    left, right = events[0]
    residual = envelope - y_curve
    residual = np.clip(residual, 0, None)

    # Mask out the primary event region ±5%
    margin = int(0.05 * N)
    mask_lo = max(0, left - margin)
    mask_hi = min(N, right + margin)
    residual_masked = residual.copy()
    residual_masked[mask_lo:mask_hi] = 0

    # Noise-floor estimate from envelope outside the primary event — used
    # to reject spurious second peaks in low-SNR signals.
    outside_idx = np.r_[0:mask_lo, mask_hi:N]
    noise_floor = (float(np.median(envelope[outside_idx]))
                   if outside_idx.size else float(np.median(envelope)))
    residual_peak = float(np.max(residual_masked))

    doublet_fit_failed = False
    # A second event is accepted only if the residual peak is both (a) at
    # least 30% of the primary amplitude AND (b) at least 3x the envelope
    # noise floor outside the primary event.
    if (residual_peak > 0.3 * amplitude
            and residual_peak > 3.0 * noise_floor):
        try:
            peak2 = int(np.argmax(residual_masked))
            initial2 = [float(np.max(residual_masked)), float(peak2), abs(stddev)]
            popt2, _ = curve_fit(gaussian, x_data, residual_masked,
                                 p0=initial2, maxfev=5000)
            amp2, mean2, std2 = popt2
            if amp2 > 0.2 * amplitude and abs(std2) > 1:
                y_curve2 = gaussian(x_data, amp2, mean2, std2)
                ev2, _ = _extract_boundary(y_curve2, amp2, threshold_frac, N)
                if ev2:
                    events.extend(ev2)
        except Exception:
            doublet_fit_failed = True

    return events, "", doublet_fit_failed


def _extract_boundary(y_curve, amplitude, threshold_frac, N):
    """Walk left/right from peak to find event boundaries.

    For a Gaussian envelope ``g(n) = A * exp(-((n-mu)^2) / (2*sigma^2))``, the
    boundary at fraction ``alpha = threshold_frac`` of the amplitude gives a
    half-width ``d = sigma * sqrt(-2 * ln(alpha))``; the extracted window is
    ``2*d``. Useful reference points:

      - ``alpha = 0.500`` ↔ FWHM (full-width at half-maximum, ≈2.355·sigma)
      - ``alpha = 0.300`` ↔ ≈3.102·sigma (~88 % of the Gaussian energy)
      - ``alpha = 0.135`` ↔ ±2·sigma   (~95 % of the Gaussian energy)
      - ``alpha = 0.0067`` ↔ ±3·sigma  (~99.7 % of the Gaussian energy)

    The project default ``threshold_frac=0.30`` is chosen to keep most of
    the true event energy inside the label while leaving a comfortable
    margin above realistic noise-floor fluctuations (empirically ≈3-5 ×
    envelope std on the current data).
    """
    threshold = threshold_frac * amplitude
    peak_idx = int(np.argmax(y_curve))

    left_idx = peak_idx
    while left_idx > 0 and y_curve[left_idx] >= threshold:
        left_idx -= 1

    right_idx = peak_idx
    while right_idx < N - 1 and y_curve[right_idx] >= threshold:
        right_idx += 1

    width_frac = (right_idx - left_idx) / N
    if width_frac < 0.01:
        return [], "width_too_small"
    if width_frac > 0.50:
        return [], "width_too_large"
    edge_margin = 0.02 * N
    if left_idx < edge_margin and right_idx > N - edge_margin:
        return [], "event_spans_full_signal"

    return [(left_idx, right_idx)], ""


def detect_events_v2(signal, fs=2_000_000, filter_order=4,
                     low_freq=7000, high_freq=80000,
                     narrow_bw=7000, threshold_frac=0.30,
                     smooth_window=200, min_height_frac=0.15,
                     min_prominence_frac=0.15, min_distance=800,
                     min_peak_width=50, local_snr_min=5.0,
                     max_events=5, tracking_ratio_min=1.5):
    """
    Detect particle event boundaries in a 1D signal (multi-event capable).

    Replaces the single-Gaussian + residual-doublet architecture with
    peak detection on a smoothed envelope + per-peak local Gaussian validation.

    Pipeline:
      1. DC removal + broadband bandpass 7–80 kHz          [same as v1]
      2. FFT → Doppler peak frequency                      [same as v1]
      3. Narrow bandpass ±narrow_bw around Doppler          [same as v1]
      4. Hilbert envelope                                   [same as v1]
      5. Smooth envelope (uniform_filter1d)                 [NEW]
      6. scipy.signal.find_peaks on smoothed envelope       [NEW]
      7. Per-peak: local Gaussian fit + boundary extraction [NEW]
      8. Merge overlapping events                           [NEW]

    Returns:
        events: list of (left_idx, right_idx) tuples
        reason: rejection reason string (empty if accepted)
        doublet_fit_failed: always False (kept for interface compat with v1)
    """
    N = len(signal)
    nyquist = fs / 2

    # Step 1: Remove DC offset + broadband bandpass
    sig = signal - np.mean(signal)
    try:
        filtered = butter_bandpass_filter(sig, low_freq, high_freq, filter_order, fs)
    except Exception:
        return [], "broadband_filter_failed", False
    filtered = filtered - np.mean(filtered)

    # Step 2: FFT → Doppler peak frequency
    amp_fft, freq_fft = FFT_calc(filtered, fs)
    amp_fft[0] = 0  # ignore DC
    doppler_freq = freq_fft[np.argmax(amp_fft)]

    if doppler_freq < low_freq or doppler_freq > high_freq:
        return [], "doppler_outside_band", False

    # Step 3: Narrow bandpass around Doppler peak (±narrow_bw)
    narrow_low = max(doppler_freq - narrow_bw, 1.0)
    narrow_high = min(doppler_freq + narrow_bw, nyquist - 1000)
    if narrow_low >= narrow_high:
        return [], "narrow_band_invalid", False
    try:
        narrow_filtered = butter_bandpass_filter(
            filtered, narrow_low, narrow_high, filter_order, fs)
    except Exception:
        return [], "narrow_bandpass_failed", False

    # Step 4: Hilbert envelope
    envelope = np.abs(hilbert(narrow_filtered))

    # Step 5: Smooth envelope (suppresses narrow-band ripple, preserves event peaks)
    smoothed = uniform_filter1d(envelope, size=smooth_window)

    # Step 6: find_peaks on smoothed envelope
    env_max = float(np.max(smoothed))
    if env_max <= 0:
        return [], "flat_envelope", False

    peaks, _ = find_peaks(
        smoothed,
        height=min_height_frac * env_max,
        distance=min_distance,
        prominence=min_prominence_frac * env_max,
        width=min_peak_width,
    )

    if len(peaks) == 0:
        return [], "no_peaks_found", False

    # Noise-floor estimate: 25th percentile of smoothed envelope is robust
    # even when many peaks are found (mask-based approach fails when peaks
    # mask most of the signal, collapsing noise_floor to 0).
    noise_floor = float(np.percentile(smoothed, 25))

    # Step 7: Per-peak local Gaussian fit + boundary extraction
    x_data = np.arange(N, dtype=np.float64)
    events = []

    widths_result = peak_widths(smoothed, peaks, rel_height=0.5)
    estimated_widths = widths_result[0]  # widths at half-prominence

    for i, pk in enumerate(peaks):
        pk_height = float(smoothed[pk])

        # Local SNR check: peak must exceed local_snr_min × noise floor
        if noise_floor > 0 and pk_height < local_snr_min * noise_floor:
            continue

        # Local window for Gaussian fit: ±2× estimated width
        est_width = max(estimated_widths[i], 100)
        window_half = int(2.0 * est_width)
        win_lo = max(0, pk - window_half)
        win_hi = min(N, pk + window_half)

        # Local Gaussian fit on raw envelope (local window only)
        local_x = x_data[win_lo:win_hi]
        local_env = envelope[win_lo:win_hi]

        try:
            p0 = [float(envelope[pk]), float(pk), float(est_width / 2.35)]
            popt, _ = curve_fit(gaussian, local_x, local_env, p0=p0, maxfev=5000)
            amp_fit, mean_fit, std_fit = popt
        except Exception:
            continue  # local Gaussian fit failed → not a real event

        if amp_fit <= 0 or abs(std_fit) < 1:
            continue

        # Boundary extraction: walk from peak to threshold_frac of local amplitude
        y_local = gaussian(x_data, amp_fit, mean_fit, abs(std_fit))
        threshold = threshold_frac * amp_fit

        peak_idx = int(np.clip(mean_fit, 0, N - 1))
        left_idx = peak_idx
        while left_idx > 0 and y_local[left_idx] >= threshold:
            left_idx -= 1
        right_idx = peak_idx
        while right_idx < N - 1 and y_local[right_idx] >= threshold:
            right_idx += 1

        # Per-event quality checks
        width_frac = (right_idx - left_idx) / N
        if width_frac < 0.01 or width_frac > 0.50:
            continue
        edge_margin = 0.02 * N
        if left_idx < edge_margin and right_idx > N - edge_margin:
            continue

        # Global tracking validation: envelope inside label must be clearly
        # elevated vs. the rest of the signal — matches the tracking audit
        # at generate_yolo_dataset.py:646-650.
        inside_mean = float(np.mean(envelope[left_idx:right_idx]))
        outside = np.concatenate([envelope[:left_idx], envelope[right_idx:]])
        if outside.size > 0:
            tracking_ratio = inside_mean / max(float(np.mean(outside)), 1e-12)
            if tracking_ratio < tracking_ratio_min:
                continue

        events.append((left_idx, right_idx))

    if not events:
        return [], "all_peaks_rejected", False

    # Cap at max_events: keep the strongest peaks by envelope height
    if len(events) > max_events:
        events_with_height = [
            (l, r, float(np.max(envelope[l:r]))) for l, r in events]
        events_with_height.sort(key=lambda x: -x[2])
        events = [(l, r) for l, r, _ in events_with_height[:max_events]]

    # Step 8: Merge overlapping events
    events.sort(key=lambda e: e[0])
    merged = [events[0]]
    for left, right in events[1:]:
        prev_left, prev_right = merged[-1]
        if left <= prev_right:
            merged[-1] = (prev_left, max(prev_right, right))
        else:
            merged.append((left, right))

    return merged, "", False


def detect_events_v3(
    signal,
    fs=2_000_000,
    filter_order=4,
    low_freq=7000,
    high_freq=80000,
    narrow_bw=7000,
    threshold_frac=0.30,
    stft_nperseg=512,
    stft_noverlap=384,
    doppler_band_hz=2000.0,
    min_doppler_concentration=0.30,
    min_height_frac=0.15,
    min_prominence_frac=0.15,
    min_distance=800,
    min_peak_width=50,
    local_snr_min=5.0,
    max_events=5,
    tracking_ratio_min=1.5,
):
    """
    Detect particle event boundaries in a 1D signal using a time-frequency
    Doppler-band power trace (STFT-based).

    Pipeline:
      1. DC removal + broadband bandpass 7-80 kHz                [same as v2]
      2. FFT -> Doppler peak frequency estimate f_d              [same as v2]
      3. STFT of the bandpass-filtered signal                    [NEW]
      4. Doppler-band power P_d(t) + total broadband power       [NEW]
         P_t(t); spectral concentration C(t) = P_d(t) / P_t(t).
      5. find_peaks on P_d(t) with height/prominence/SNR gates   [NEW]
      6. Per-peak boundary extraction (P_d >= threshold_frac*P_peak)  [NEW]
         + spectral-concentration gate (C(t) >= min_doppler_concentration
         on average over the candidate window). This is the gate that
         distinguishes a tonal Doppler carrier (real particle) from a
         flat-spectrum transient (broadband interference) — the central
         expert criterion for event annotation.
      7. Tracking-ratio gate on the narrow Hilbert envelope      [same as v2]
      8. Merge overlapping events                                [same as v2]

    Returns:
        events: list of (left_idx, right_idx) tuples in samples
        reason: rejection reason string (empty if accepted)
        doublet_fit_failed: always False (kept for v1/v2 interface compat)
    """
    N = len(signal)
    nyquist = fs / 2

    # Step 1: Remove DC offset + broadband bandpass
    sig = signal - np.mean(signal)
    try:
        filtered = butter_bandpass_filter(sig, low_freq, high_freq, filter_order, fs)
    except Exception:
        return [], "broadband_filter_failed", False
    filtered = filtered - np.mean(filtered)

    # Step 2: FFT → Doppler peak frequency
    amp_fft, freq_fft = FFT_calc(filtered, fs)
    amp_fft[0] = 0  # ignore DC
    doppler_freq = freq_fft[np.argmax(amp_fft)]

    if doppler_freq < low_freq or doppler_freq > high_freq:
        return [], "doppler_outside_band", False

    # Step 3: STFT of the bandpass-filtered signal
    freqs, _times_frame, Sxx = spectrogram(
        filtered, fs=fs, nperseg=stft_nperseg,
        noverlap=stft_noverlap, window="hann", mode="psd",
    )
    # freqs.shape = (n_freq_bins,)
    # Sxx.shape   = (n_freq_bins, n_frames)

    # Step 4: Doppler-band power trace P_d(t)
    band_mask = (
        (freqs >= max(doppler_freq - doppler_band_hz, 0))
        & (freqs <= doppler_freq + doppler_band_hz)
    )
    if not band_mask.any():
        return [], "doppler_band_empty", False

    P_d = Sxx[band_mask, :].sum(axis=0)   # shape (n_frames,)
    hop = stft_nperseg - stft_noverlap

    # Total broadband power per frame for the spectral-concentration gate.
    # A tonal Doppler carrier concentrates power inside the narrow band
    # (C ~ 0.5-0.8); a flat-spectrum transient disperses it across the
    # whole 7-80 kHz band (C ~ doppler_band_hz / (high_freq - low_freq) ~ 0.05).
    total_mask = (freqs >= low_freq) & (freqs <= high_freq)
    if not total_mask.any():
        return [], "broadband_band_empty", False
    P_total = Sxx[total_mask, :].sum(axis=0) + 1e-12
    concentration = P_d / P_total      # C(t) in [0, 1]

    P_max = float(P_d.max())
    if P_max <= 0:
        return [], "flat_doppler_band", False

    # Step 5: find_peaks on P_d(t)
    # Convert sample-domain distances to STFT frames
    min_dist_frames = max(1, int(round(min_distance / hop)))
    min_width_frames = max(1, int(round(min_peak_width / hop)))

    peaks, _ = find_peaks(
        P_d,
        height=min_height_frac * P_max,
        prominence=min_prominence_frac * P_max,
        distance=min_dist_frames,
        width=min_width_frames,
    )

    if len(peaks) == 0:
        return [], "no_peaks_found", False

    # Noise-floor estimate: 25th percentile of P_d is robust to multiple peaks
    noise_floor = float(np.percentile(P_d, 25))

    # Step 6: Per-peak boundary extraction on P_d + tracking-ratio gate.
    # Build the narrow-band Hilbert envelope once (reused for all peaks).
    narrow_low = max(doppler_freq - narrow_bw, 1.0)
    narrow_high = min(doppler_freq + narrow_bw, nyquist - 1000)
    if narrow_low >= narrow_high:
        return [], "narrow_band_invalid", False
    try:
        narrow_filtered = butter_bandpass_filter(
            filtered, narrow_low, narrow_high, filter_order, fs)
    except Exception:
        return [], "narrow_bandpass_failed", False
    envelope = np.abs(hilbert(narrow_filtered))

    events = []
    for f_pk in peaks:
        pk_height = float(P_d[f_pk])

        # Local SNR check: peak must exceed local_snr_min x noise floor
        if noise_floor > 0 and pk_height < local_snr_min * noise_floor:
            continue

        # Walk left/right from the peak frame until P_d drops below threshold
        threshold = threshold_frac * pk_height
        left = f_pk
        while left > 0 and P_d[left] >= threshold:
            left -= 1
        right = f_pk
        while right < len(P_d) - 1 and P_d[right] >= threshold:
            right += 1

        # Spectral-concentration gate: the candidate window must be
        # dominated by power inside the narrow Doppler band, not spread
        # across the whole broadband. This is the central expert
        # criterion that separates a tonal carrier (true particle) from
        # a flat-spectrum transient.
        c_mean = float(concentration[left:right + 1].mean())
        if c_mean < min_doppler_concentration:
            continue

        # Convert frame indices to sample indices using the centre of
        # each STFT frame so the extracted width is unbiased
        # (boundary-extension by stft_nperseg on the right would bias
        # measured_width by ~+stft_nperseg samples).
        half_win = stft_nperseg // 2
        left_sample = max(0, int(left * hop + half_win))
        right_sample = min(N, int(right * hop + half_win))

        # Per-event quality checks
        width_frac = (right_sample - left_sample) / N
        if width_frac < 0.01 or width_frac > 0.50:
            continue
        edge_margin = 0.02 * N
        if left_sample < edge_margin and right_sample > N - edge_margin:
            continue

        # Tracking-ratio gate: narrow-band envelope inside label must be
        # clearly elevated vs. the rest of the signal (same gate as v2).
        inside_mean = float(np.mean(envelope[left_sample:right_sample]))
        outside = np.concatenate([envelope[:left_sample], envelope[right_sample:]])
        if outside.size > 0:
            ratio = inside_mean / max(float(np.mean(outside)), 1e-12)
            if ratio < tracking_ratio_min:
                continue

        events.append((left_sample, right_sample))

    if not events:
        return [], "all_peaks_rejected", False

    # Step 7: Cap at max_events — keep peaks with highest P_d value
    if len(events) > max_events:
        events_with_height = [
            (l, r, float(P_d[int(round((l / hop + r / hop) / 2))]))
            for l, r in events
        ]
        events_with_height.sort(key=lambda x: -x[2])
        events = [(l, r) for l, r, _ in events_with_height[:max_events]]

    # Step 8: Merge overlapping events
    events.sort(key=lambda e: e[0])
    merged = [events[0]]
    for left, right in events[1:]:
        prev_left, prev_right = merged[-1]
        if left <= prev_right:
            merged[-1] = (prev_left, max(prev_right, right))
        else:
            merged.append((left, right))

    return merged, "", False


# ── Data augmentation (for class balancing on train split) ─────────────────

def augment_signal(signal, events, rng):
    """
    Generate an augmented copy of a 1D signal for oversampling minority classes.

    Applies mild amplitude scaling and/or additive Gaussian noise. Event
    boundaries are deliberately NOT shifted so labels remain valid without
    re-running the detection pipeline.

    Args:
        signal: 1D numpy array.
        events: list of (left_idx, right_idx) tuples.
        rng: numpy.random.Generator instance.

    Returns:
        (augmented_signal, events) — events returned unchanged.
    """
    aug_type = rng.choice(["amplitude", "noise", "combined"])
    N = len(signal)

    if aug_type == "amplitude":
        factor = rng.uniform(0.85, 1.15)
        return signal * factor, events

    if aug_type == "noise":
        sigma = float(np.std(signal)) * rng.uniform(0.03, 0.08)
        return signal + rng.normal(0, sigma, N), events

    # combined: mild amplitude + mild additive noise
    factor = rng.uniform(0.9, 1.1)
    sigma = float(np.std(signal)) * rng.uniform(0.03, 0.06)
    return signal * factor + rng.normal(0, sigma, N), events


def balance_classes(samples, particle_class_ids, rng, target=0):
    """
    Oversample minority particle classes via `augment_signal` until all reach
    `target` samples. Noise / background samples are untouched.

    Only the NEW augmented samples are returned (originals stay in `samples`)
    so the caller can write them with a distinct file prefix for auditability.

    Args:
        samples: list of (class_id, signal, events) — the split to balance.
        particle_class_ids: iterable of class ids to balance (e.g. {0, 1, 2}).
        rng: numpy.random.Generator instance.
        target: target count per class. If <= 0, uses the max class count.

    Returns:
        added: list of (class_id, aug_signal, events) for new synthetic samples.
        added_counts: dict {class_id: count_added}.
        target_used: the target sample count actually applied.
    """
    particle_class_ids = set(particle_class_ids)
    counts = {cid: 0 for cid in particle_class_ids}
    for cid, _, _ in samples:
        if cid in particle_class_ids:
            counts[cid] += 1

    if target <= 0:
        target = max(counts.values()) if counts else 0

    added = []
    added_counts = {cid: 0 for cid in particle_class_ids}

    for cid in sorted(particle_class_ids):
        needed = target - counts.get(cid, 0)
        if needed <= 0:
            continue
        source = [s for s in samples if s[0] == cid]
        if not source:
            continue
        for _ in range(needed):
            _, signal, events = source[int(rng.integers(0, len(source)))]
            aug_sig, aug_ev = augment_signal(signal, events, rng)
            added.append((cid, aug_sig, aug_ev))
            added_counts[cid] += 1

    return added, added_counts, target


def _write_sample(output_dir, split_name, basename, signal, events, cid):
    """Write a single (.npy, .txt) pair into the split directory."""
    np.save(os.path.join(output_dir, split_name, "signals",
                         f"{basename}.npy"), signal)
    lbl_path = os.path.join(output_dir, split_name, "labels", f"{basename}.txt")
    N = len(signal)
    with open(lbl_path, "w") as f:
        for left, right in events:
            center = (left + right) / (2.0 * N)
            width = (right - left) / float(N)
            f.write(f"{cid} {center:.6f} {width:.6f}\n")


# ── Post-generation validation ──────────────────────────────────────────────

def _validate_dataset(output_dir, class_names):
    """
    Verify that every .npy has a matching .txt and all label values are valid.

    Returns True if validation passes, False otherwise.
    """
    nc = len(class_names)
    errors = []
    total_signals = 0
    total_labels = 0

    for split in ["train", "val", "test"]:
        sig_dir = os.path.join(output_dir, split, "signals")
        lbl_dir = os.path.join(output_dir, split, "labels")

        if not os.path.isdir(sig_dir) or not os.path.isdir(lbl_dir):
            errors.append(f"{split}: missing signals/ or labels/ directory")
            continue

        sig_files = {os.path.splitext(f)[0]
                     for f in os.listdir(sig_dir) if f.endswith(".npy")}
        lbl_files = {os.path.splitext(f)[0]
                     for f in os.listdir(lbl_dir) if f.endswith(".txt")}

        total_signals += len(sig_files)
        total_labels += len(lbl_files)

        # Check 1:1 correspondence
        missing_labels = sig_files - lbl_files
        missing_signals = lbl_files - sig_files
        if missing_labels:
            errors.append(
                f"{split}: {len(missing_labels)} signals without labels: "
                f"{sorted(missing_labels)[:5]}")
        if missing_signals:
            errors.append(
                f"{split}: {len(missing_signals)} labels without signals: "
                f"{sorted(missing_signals)[:5]}")

        # Validate label contents
        for basename in sorted(lbl_files):
            lbl_path = os.path.join(lbl_dir, f"{basename}.txt")
            with open(lbl_path, "r") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 3:
                        errors.append(
                            f"{split}/{basename}.txt:{line_num}: "
                            f"expected 3 values, got {len(parts)}")
                        continue
                    try:
                        class_id = int(parts[0])
                        center = float(parts[1])
                        width = float(parts[2])
                    except ValueError:
                        errors.append(
                            f"{split}/{basename}.txt:{line_num}: "
                            f"non-numeric values")
                        continue
                    if class_id < 0 or class_id >= nc:
                        errors.append(
                            f"{split}/{basename}.txt:{line_num}: "
                            f"class_id {class_id} outside [0, {nc})")
                    if center < 0 or center > 1:
                        errors.append(
                            f"{split}/{basename}.txt:{line_num}: "
                            f"center {center:.6f} outside [0, 1]")
                    if width < 0 or width > 1:
                        errors.append(
                            f"{split}/{basename}.txt:{line_num}: "
                            f"width {width:.6f} outside [0, 1]")
                    if center - width / 2 < -1e-6:
                        errors.append(
                            f"{split}/{basename}.txt:{line_num}: "
                            f"left edge {center - width/2:.6f} < 0")
                    if center + width / 2 > 1 + 1e-6:
                        errors.append(
                            f"{split}/{basename}.txt:{line_num}: "
                            f"right edge {center + width/2:.6f} > 1")

    if errors:
        print(f"\nWARNING: Dataset validation found {len(errors)} issue(s):")
        for err in errors[:20]:
            print(f"  - {err}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")
        return False
    else:
        print(f"\nValidation passed: {total_signals} signals, "
              f"{total_labels} labels, all bounds valid")
        return True


def _audit_tracking_quality(
    output_dir, class_names, fs=2_000_000,
    strict: bool = False,
    off_target_max: float = 0.05,
    wide_max: float = 0.03,
):
    """
    Audit whether each label window actually lands on an elevated region of
    the narrow-band Hilbert envelope that the detector used.

    For every event, we compute:
        ratio = mean(env inside label) / mean(env outside label)
    A ratio >= 1.5 means the label tracks a genuine burst. Augmented samples
    are skipped because they share labels with their source signal.

    When ``strict=True``, this function raises ``RuntimeError`` if any class
    exceeds ``off_target_max`` (default 5 %) or ``wide_max`` (default 3 %) —
    turning the audit into a CI-grade gate. Otherwise it only warns.
    """
    from collections import defaultdict
    tally = defaultdict(lambda: {"total": 0, "tracks": 0, "wide": 0})

    for split in ("train", "val", "test"):
        sig_dir = os.path.join(output_dir, split, "signals")
        lbl_dir = os.path.join(output_dir, split, "labels")
        if not os.path.isdir(sig_dir) or not os.path.isdir(lbl_dir):
            continue
        for fname in sorted(os.listdir(lbl_dir)):
            if not fname.endswith(".txt"):
                continue
            base = os.path.splitext(fname)[0]
            if "_aug_" in base:
                continue
            cls = base.split("_", 1)[0]
            if cls not in class_names:
                continue
            with open(os.path.join(lbl_dir, fname)) as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if not lines:
                continue
            sig_path = os.path.join(sig_dir, base + ".npy")
            if not os.path.isfile(sig_path):
                continue
            signal = np.load(sig_path)
            N = len(signal)

            # Reconstruct the same narrow-band envelope the detector used.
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
            nlow = max(doppler - 7000, 1.0)
            nhigh = min(doppler + 7000, fs / 2 - 1000)
            try:
                narrow = butter_bandpass_filter(filt, nlow, nhigh, 4, fs)
            except Exception:
                continue
            env = np.abs(hilbert(narrow))

            for ln in lines:
                parts = ln.split()
                if len(parts) != 3:
                    continue
                try:
                    c = float(parts[1])
                    w = float(parts[2])
                except ValueError:
                    continue
                left = int(max(0, (c - w / 2) * N))
                right = int(min(N, (c + w / 2) * N))
                if right <= left:
                    continue
                inside = env[left:right]
                outside = env[np.r_[0:left, right:N]]
                if inside.size == 0 or outside.size == 0:
                    continue
                ratio = inside.mean() / max(outside.mean(), 1e-12)
                t = tally[cls]
                t["total"] += 1
                if ratio >= 1.5:
                    t["tracks"] += 1
                if w >= 0.50:
                    t["wide"] += 1

    if not tally:
        return

    print("\nTracking audit — label windows vs narrow-band envelope:")
    print(f"  {'class':<6} {'events':>7} {'%tracks':>9} {'%off':>7} {'%wide':>7}")
    regressions = []
    for cls in class_names:
        t = tally.get(cls)
        if not t or t["total"] == 0:
            continue
        total = t["total"]
        off = total - t["tracks"]
        pct_off = 100.0 * off / total
        pct_wide = 100.0 * t["wide"] / total
        print(f"  {cls:<6} {total:>7} "
              f"{100*t['tracks']/total:>8.1f}% "
              f"{pct_off:>6.1f}% {pct_wide:>6.1f}%")
        if pct_off > 100.0 * off_target_max or pct_wide > 100.0 * wide_max:
            regressions.append((cls, pct_off, pct_wide))

    if regressions:
        header = (
            f"label-quality regression detected "
            f"(off > {100*off_target_max:.1f}% or wide > {100*wide_max:.1f}%):"
        )
        if strict:
            msg_lines = [f"FATAL: {header}"]
            for cls, pct_off, pct_wide in regressions:
                msg_lines.append(f"  {cls}: off={pct_off:.1f}%, wide={pct_wide:.1f}%")
            raise RuntimeError("\n".join(msg_lines))
        print(f"  WARNING: {header}")
        for cls, pct_off, pct_wide in regressions:
            print(f"    {cls}: off={pct_off:.1f}%, wide={pct_wide:.1f}%")


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate 1D YOLO dataset for particle event detection")
    parser.add_argument("--output", type=str, default="./yolo_dataset",
                        help="Output directory")
    parser.add_argument("--data_root", type=str, default=".",
                        help="Root dir containing particle folders")
    parser.add_argument("--noise_dir", type=str, default="../P0/data/Noise",
                        help="Noise directory (relative to data_root)")
    parser.add_argument("--fs", type=int, default=2_000_000,
                        help="Sampling frequency in Hz")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--threshold", type=float, default=0.30,
                        help="Gaussian amplitude threshold fraction for boundaries. "
                             "alpha=0.500↔FWHM, alpha=0.135↔±2sigma, alpha=0.30 (default) "
                             "corresponds to a half-width ~1.55sigma (88%% energy).")
    parser.add_argument("--peak_ratio", type=float, default=1.5,
                        help="Min ratio of Gaussian peak to edge values")
    parser.add_argument("--noise_target", type=int, default=0,
                        help="Target noise sample count (0 = use all full files)")
    parser.add_argument("--noise_segment_len", type=int, default=0,
                        help="Slice noise into segments of this length (0 = use full files)")
    parser.add_argument("--relaxed_peak_ratio", type=float, default=0.0,
                        help="Relaxed peak_ratio for retry on peak_not_localized "
                             "(0 = disabled, default). WARNING: a non-zero value "
                             "preferentially rescues weak signals (empirically "
                             "biased toward the 2um class). Enable explicitly "
                             "if you are aware of the asymmetric bias.")
    parser.add_argument("--retry_gaussian",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Retry gaussian_fit_failed with broader initial guess "
                             "(stddev=N/5, maxfev=20000). Enabled by default.")
    parser.add_argument("--detector", type=str, default="v2",
                        choices=["v1", "v2", "v3"],
                        help="Event detection algorithm: v1 (single Gaussian + "
                             "residual doublet), v2 (multi-peak find_peaks + "
                             "local Gaussian), or v3 (STFT Doppler-band power "
                             "trace). Default: v2.")
    # v2-specific tuning parameters
    parser.add_argument("--smooth_window", type=int, default=200,
                        help="[v2] Envelope smoothing window in samples (default: 200)")
    parser.add_argument("--min_prominence_frac", type=float, default=0.15,
                        help="[v2] Min peak prominence as fraction of max (default: 0.15)")
    parser.add_argument("--min_height_frac", type=float, default=0.15,
                        help="[v2] Min peak height as fraction of max (default: 0.15)")
    parser.add_argument("--min_distance", type=int, default=800,
                        help="[v2] Min distance between peaks in samples (default: 800)")
    parser.add_argument("--min_peak_width", type=int, default=50,
                        help="[v2] Min peak width in samples (default: 50)")
    parser.add_argument("--local_snr_min", type=float, default=5.0,
                        help="[v2] Min local SNR: peak / noise floor (default: 5.0)")
    parser.add_argument("--tracking_ratio_min", type=float, default=1.5,
                        help="[v2] Min global tracking ratio: inside/outside envelope mean (default: 1.5)")
    parser.add_argument("--max_events", type=int, default=5,
                        help="[v2] Max events per signal; keep strongest (default: 5)")
    # v3-specific tuning parameters
    parser.add_argument("--stft-nperseg", type=int, default=512,
                        help="[v3] STFT window size in samples (default: 512)")
    parser.add_argument("--stft-noverlap", type=int, default=384,
                        help="[v3] STFT overlap in samples (default: 384, hop=128)")
    parser.add_argument("--doppler-band-hz", type=float, default=2000.0,
                        help="[v3] Half-width of the Doppler band integrated for "
                             "the time-frequency power trace, in Hz (default: 2000.0)")
    parser.add_argument("--min-doppler-concentration", type=float, default=0.30,
                        help="[v3] Min ratio P_doppler_narrow / P_broadband "
                             "averaged over the candidate window (default: 0.30). "
                             "Critical gate that distinguishes a tonal carrier "
                             "(real particle) from a flat-spectrum transient. "
                             "Lower = permissive; 0 = disabled.")
    parser.add_argument("--balance",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Oversample minority particle classes via augmentation "
                             "in the TRAIN split only (default: enabled).")
    parser.add_argument("--balance_target", type=int, default=0,
                        help="Target sample count per particle class after "
                             "balancing (0 = use max accepted class count).")
    parser.add_argument("--audit-strict",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Make the post-generation tracking audit fatal "
                             "when any class exceeds --audit-off-target-max or "
                             "--audit-wide-max. Use --no-audit-strict to keep "
                             "the legacy warn-only behaviour.")
    parser.add_argument("--audit-off-target-max", type=float, default=0.05,
                        help="Max fraction of off-target labels per class before "
                             "--audit-strict fails the run (default 0.05 = 5 %).")
    parser.add_argument("--audit-wide-max", type=float, default=0.03,
                        help="Max fraction of too-wide labels per class before "
                             "--audit-strict fails the run (default 0.03 = 3 %).")
    args = parser.parse_args()

    np.random.seed(args.seed)
    print(f"Using detector: {args.detector}")

    PARTICLE_SIGNAL_LEN = 16384

    # Class definitions: id → (name, folder)
    CLASSES = [
        (0, "2um",  "C1_HF_5_10_2um_doublet2"),
        (1, "4um",  "C1_HF_5_10_4um_doublet"),
        (2, "10um", "C1_HF_5_10_10um_doublet"),
    ]
    # Detection task: only particles are real classes. Noise signals are
    # included as BACKGROUND (empty labels) — they help reduce false positives
    # but are not predicted as a class.
    CLASS_NAMES = ["2um", "4um", "10um"]           # exposed to YOLO (nc = 3)
    ALL_NAMES = CLASS_NAMES + ["noise"]            # internal, incl. background
    NOISE_CLASS_ID = 3                             # internal tag for background
    PARTICLE_CLASS_IDS = {0, 1, 2}

    # ── Process particle signals ────────────────────────────────────────────
    all_samples = []        # (class_id, signal_array, events_list)
    rejection_log = {}      # class_id → {reason: count}
    rejection_details = []  # per-sample rejection/audit data for CSV
    accept_count = {}
    doublet_fit_failures = 0

    for cid, cname, folder_name in CLASSES:
        folder = os.path.join(args.data_root, folder_name)
        if not os.path.isdir(folder):
            print(f"WARNING: folder not found: {folder}, skipping class {cname}")
            continue

        files = sorted(f for f in os.listdir(folder) if f.endswith(".npy"))
        print(f"[{cname}] Processing {len(files)} files from {folder}")

        rejection_log[cid] = {}
        accept_count[cid] = 0

        for fname in files:
            fpath = os.path.join(folder, fname)
            signal = np.load(fpath)

            note = ""

            if args.detector == "v3":
                events, reason, doublet_failed = detect_events_v3(
                    signal, fs=args.fs, threshold_frac=args.threshold,
                    stft_nperseg=args.stft_nperseg,
                    stft_noverlap=args.stft_noverlap,
                    doppler_band_hz=args.doppler_band_hz,
                    min_doppler_concentration=args.min_doppler_concentration,
                    min_height_frac=args.min_height_frac,
                    min_prominence_frac=args.min_prominence_frac,
                    min_distance=args.min_distance,
                    min_peak_width=args.min_peak_width,
                    local_snr_min=args.local_snr_min,
                    max_events=args.max_events,
                    tracking_ratio_min=args.tracking_ratio_min)
            elif args.detector == "v2":
                events, reason, doublet_failed = detect_events_v2(
                    signal, fs=args.fs, threshold_frac=args.threshold,
                    smooth_window=args.smooth_window,
                    min_height_frac=args.min_height_frac,
                    min_prominence_frac=args.min_prominence_frac,
                    min_distance=args.min_distance,
                    min_peak_width=args.min_peak_width,
                    local_snr_min=args.local_snr_min,
                    max_events=args.max_events,
                    tracking_ratio_min=args.tracking_ratio_min)
            else:
                # v1: single Gaussian + residual doublet with retry logic
                events, reason, doublet_failed = detect_events_v1(
                    signal, fs=args.fs, threshold_frac=args.threshold,
                    peak_ratio=args.peak_ratio)

                # Retry peak_not_localized with relaxed threshold
                if (not events and reason == "peak_not_localized"
                        and args.relaxed_peak_ratio > 0):
                    events, reason, doublet_failed = detect_events_v1(
                        signal, fs=args.fs, threshold_frac=args.threshold,
                        peak_ratio=args.relaxed_peak_ratio)
                    if events:
                        note = "accepted_relaxed"

                # Retry gaussian_fit_failed with broader initial guess
                if (not events and reason == "gaussian_fit_failed"
                        and args.retry_gaussian):
                    events, reason, doublet_failed = detect_events_v1(
                        signal, fs=args.fs, threshold_frac=args.threshold,
                        peak_ratio=args.peak_ratio,
                        gaussian_stddev_divisor=5.0, gaussian_maxfev=20000)

            if not events:
                rejection_log[cid][reason] = rejection_log[cid].get(reason, 0) + 1
                rejection_details.append({
                    "file": fname, "class": cname,
                    "reason": reason, "note": ""
                })
                continue

            # Log relaxed acceptances for audit (v1 only)
            if note:
                rejection_details.append({
                    "file": fname, "class": cname,
                    "reason": "accepted_relaxed", "note": "accepted_relaxed"
                })

            # Track doublet fit failures (informational — event still accepted)
            if doublet_failed:
                doublet_fit_failures += 1
                rejection_details.append({
                    "file": fname, "class": cname,
                    "reason": "doublet_fit_failed", "note": "warning_only"
                })

            all_samples.append((cid, signal, events))
            accept_count[cid] += 1

    # ── Process noise signals ───────────────────────────────────────────────
    if os.path.isabs(args.noise_dir):
        noise_dir = args.noise_dir
    else:
        noise_dir = os.path.join(args.data_root, args.noise_dir)

    noise_files = sorted(f for f in os.listdir(noise_dir) if f.endswith(".npy"))
    print(f"[noise] Loading {len(noise_files)} files from {noise_dir}")

    noise_segments = []
    seg_len = args.noise_segment_len

    for fname in noise_files:
        fpath = os.path.join(noise_dir, fname)
        signal = np.load(fpath)

        if seg_len > 0 and len(signal) >= seg_len:
            # Slice into non-overlapping segments
            n_segs = len(signal) // seg_len
            for i in range(n_segs):
                segment = signal[i * seg_len : (i + 1) * seg_len]
                noise_segments.append(segment)
        else:
            noise_segments.append(signal)

    # Optionally subsample noise to target count
    if args.noise_target > 0 and len(noise_segments) > args.noise_target:
        chosen = np.random.choice(len(noise_segments), args.noise_target, replace=False)
        noise_segments = [noise_segments[i] for i in sorted(chosen)]

    # Noise length mismatch warning
    if noise_segments:
        noise_signal_len = len(noise_segments[0])
        if noise_signal_len != PARTICLE_SIGNAL_LEN:
            print(f"\nWARNING: Noise segments have length {noise_signal_len}, "
                  f"but particle signals have length {PARTICLE_SIGNAL_LEN}. "
                  f"Models expecting uniform input may need padding/truncation.")
    else:
        noise_signal_len = PARTICLE_SIGNAL_LEN

    for seg in noise_segments:
        all_samples.append((NOISE_CLASS_ID, seg, []))

    accept_count[NOISE_CLASS_ID] = len(noise_segments)
    rejection_log[NOISE_CLASS_ID] = {}

    # ── Summary before split ────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("Accepted samples per class:")
    for cid in sorted(accept_count):
        print(f"  {ALL_NAMES[cid]:>6s}: {accept_count[cid]}")
    total_accepted = sum(accept_count.values())
    print(f"  {'TOTAL':>6s}: {total_accepted}")

    total_rejected = sum(sum(v.values()) for v in rejection_log.values())
    if total_rejected:
        print(f"\nRejected signals ({total_rejected} total):")
        for cid in sorted(rejection_log):
            reasons = rejection_log[cid]
            if reasons:
                print(f"  {ALL_NAMES[cid]}:")
                for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
                    print(f"    {reason}: {count}")

    if doublet_fit_failures:
        print(f"\nDoublet fit failures (silent): {doublet_fit_failures}")

    # ── Write rejection log CSV ─────────────────────────────────────────────
    if rejection_details:
        csv_path = os.path.join(args.output, "rejection_log.csv")
        os.makedirs(args.output, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["file", "class", "reason", "note"])
            writer.writeheader()
            writer.writerows(rejection_details)
        print(f"\nRejection log written to: {csv_path} "
              f"({len(rejection_details)} entries)")

    # ── Stratified train / val / test split ─────────────────────────────────
    labels = [s[0] for s in all_samples]
    indices = np.arange(len(all_samples))

    val_test_ratio = args.val_ratio + args.test_ratio
    train_idx, temp_idx = train_test_split(
        indices, test_size=val_test_ratio,
        stratify=labels, random_state=args.seed)

    temp_labels = [labels[i] for i in temp_idx]
    relative_test = args.test_ratio / val_test_ratio
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=relative_test,
        stratify=temp_labels, random_state=args.seed)

    train_samples = [all_samples[i] for i in train_idx]
    val_samples = [all_samples[i] for i in val_idx]
    test_samples = [all_samples[i] for i in test_idx]

    # ── Class balancing via augmentation (TRAIN split only) ────────────────
    # Only the train split is oversampled so val/test remain pristine for
    # unbiased evaluation and no data leakage can occur.
    augmented_samples = []
    added_counts = {cid: 0 for cid in PARTICLE_CLASS_IDS}
    balance_target_used = 0

    if args.balance:
        aug_rng = np.random.default_rng(args.seed + 1)
        augmented_samples, added_counts, balance_target_used = balance_classes(
            train_samples, PARTICLE_CLASS_IDS, aug_rng,
            target=args.balance_target)
        total_added = sum(added_counts.values())
        print(f"\nClass balancing (train only): "
              f"target={balance_target_used}/class, "
              f"{total_added} augmented samples added")
        for cid in sorted(PARTICLE_CLASS_IDS):
            print(f"  {ALL_NAMES[cid]:>6s}: +{added_counts.get(cid, 0)}")

    split_samples = {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
    }

    # ── Create directory structure ──────────────────────────────────────────
    for split in split_samples:
        os.makedirs(os.path.join(args.output, split, "signals"), exist_ok=True)
        os.makedirs(os.path.join(args.output, split, "labels"), exist_ok=True)

    # ── Write original samples ──────────────────────────────────────────────
    counters = {s: {c: 0 for c in range(len(ALL_NAMES))} for s in split_samples}
    aug_counters = {c: 0 for c in range(len(CLASS_NAMES))}

    for split_name, sample_list in split_samples.items():
        for cid, signal, events in sample_list:
            seq = counters[split_name][cid]
            counters[split_name][cid] += 1
            basename = f"{ALL_NAMES[cid]}_{split_name}_{seq:04d}"
            _write_sample(args.output, split_name, basename,
                          signal, events, cid)

    # ── Write augmented samples (train only, distinct prefix) ──────────────
    for cid, signal, events in augmented_samples:
        seq = aug_counters[cid]
        aug_counters[cid] += 1
        basename = f"{ALL_NAMES[cid]}_train_aug_{seq:04d}"
        _write_sample(args.output, "train", basename, signal, events, cid)
        counters["train"][cid] += 1  # include augmented in train totals

    # ── Print split summary ─────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"Dataset written to: {os.path.abspath(args.output)}\n")
    header = (f"{'Split':<8}"
              + "".join(f"{c:<10}" for c in ALL_NAMES)
              + f"{'Total':<8}")
    print(header)
    print("-" * len(header))
    for split_name in ["train", "val", "test"]:
        counts = [counters[split_name][c] for c in range(len(ALL_NAMES))]
        total = sum(counts)
        row = (f"{split_name:<8}"
               + "".join(f"{c:<10}" for c in counts)
               + f"{total:<8}")
        print(row)

    # ── Write dataset.yaml ──────────────────────────────────────────────────
    # Every CLI flag that influences the ground-truth is archived under
    # ``generation_params`` so two datasets produced from the same raw
    # folders with different params are distinguishable from the YAML
    # alone (reproducibility).
    yaml_data = {
        "path": os.path.abspath(args.output),
        "train": "train/signals",
        "val": "val/signals",
        "test": "test/signals",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
        "sampling_frequency_hz": args.fs,
        "signal_lengths": {
            "particles": PARTICLE_SIGNAL_LEN,
            "noise": noise_signal_len,
        },
        "generation_params": {
            "seed": int(args.seed),
            "data_root": os.path.abspath(args.data_root),
            "noise_dir": args.noise_dir,
            "splits": {
                "train_ratio": float(args.train_ratio),
                "val_ratio": float(args.val_ratio),
                "test_ratio": float(args.test_ratio),
            },
            "detector": {
                "version": args.detector,
                "threshold_frac": float(args.threshold),
                "peak_ratio": float(args.peak_ratio),
                "relaxed_peak_ratio": float(args.relaxed_peak_ratio),
                "retry_gaussian": bool(args.retry_gaussian),
                # v2-specific params (logged regardless of version for easy
                # A/B comparison; ignored at read time if version == "v1").
                "smooth_window": int(args.smooth_window),
                "min_prominence_frac": float(args.min_prominence_frac),
                "min_height_frac": float(args.min_height_frac),
                "min_distance": int(args.min_distance),
                "min_peak_width": int(args.min_peak_width),
                "local_snr_min": float(args.local_snr_min),
                "tracking_ratio_min": float(args.tracking_ratio_min),
                "max_events": int(args.max_events),
                # v3-specific params (logged regardless of version for easy
                # A/B comparison; ignored at read time if version != "v3").
                "stft_nperseg": int(args.stft_nperseg),
                "stft_noverlap": int(args.stft_noverlap),
                "doppler_band_hz": float(args.doppler_band_hz),
                "min_doppler_concentration": float(args.min_doppler_concentration),
            },
            "noise": {
                "target": int(args.noise_target),
                "segment_len": int(args.noise_segment_len),
            },
            "augmentation": {
                "balance": bool(args.balance),
                "balance_target": int(args.balance_target),
            },
            "audit": {
                "strict": bool(args.audit_strict),
                "off_target_max": float(args.audit_off_target_max),
                "wide_max": float(args.audit_wide_max),
            },
        },
        "splits": {
            sn: {
                **{CLASS_NAMES[c]: counters[sn][c]
                   for c in range(len(CLASS_NAMES))},
                "background": counters[sn][NOISE_CLASS_ID],
            }
            for sn in ["train", "val", "test"]
        },
        "balancing": {
            "enabled": bool(args.balance),
            "target_per_class": int(balance_target_used),
            "added_train": {
                CLASS_NAMES[cid]: int(added_counts.get(cid, 0))
                for cid in sorted(PARTICLE_CLASS_IDS)
            },
        },
    }
    yaml_path = os.path.join(args.output, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

    print(f"\nConfig written to: {yaml_path}")

    # ── Post-generation validation ──────────────────────────────────────────
    _validate_dataset(args.output, CLASS_NAMES)
    _audit_tracking_quality(
        args.output, CLASS_NAMES, fs=args.fs,
        strict=bool(args.audit_strict),
        off_target_max=float(args.audit_off_target_max),
        wide_max=float(args.audit_wide_max),
    )


if __name__ == "__main__":
    main()
