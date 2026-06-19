"""Event-detection helpers used by YOLO dataset generation and audits."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, find_peaks, hilbert, peak_widths, spectrogram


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


def detect_events_v1(signal, fs=2_000_000, filter_order=4,
                  low_freq=7000, high_freq=80000,
                  narrow_bw=7000, threshold_frac=0.30,
                  peak_ratio=1.5,
                  gaussian_stddev_divisor=10.0,
                  gaussian_maxfev=10000):
    """Detect particle event boundaries in a 1D signal."""
    N = len(signal)
    nyquist = fs / 2
    sig = signal - np.mean(signal)
    try:
        filtered = butter_bandpass_filter(sig, low_freq, high_freq, filter_order, fs)
    except Exception:
        return [], "broadband_filter_failed", False
    filtered = filtered - np.mean(filtered)

    amp_fft, freq_fft = FFT_calc(filtered, fs)
    amp_fft[0] = 0
    doppler_freq = freq_fft[np.argmax(amp_fft)]

    if doppler_freq < low_freq or doppler_freq > high_freq:
        return [], "doppler_outside_band", False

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

    y_curve = gaussian(x_data, amplitude, mean, stddev)
    peak_val = np.max(y_curve)
    edge_val = max(y_curve[0], y_curve[-1])
    if edge_val > 0 and peak_val / edge_val < peak_ratio:
        return [], "peak_not_localized", False
    if abs(stddev) > 0.25 * N:
        return [], "gaussian_too_broad", False

    events, reason = _extract_boundary(y_curve, amplitude, threshold_frac, N)
    if not events:
        return [], reason, False

    left, right = events[0]
    residual = envelope - y_curve
    residual = np.clip(residual, 0, None)
    margin = int(0.05 * N)
    mask_lo = max(0, left - margin)
    mask_hi = min(N, right + margin)
    residual_masked = residual.copy()
    residual_masked[mask_lo:mask_hi] = 0
    outside_idx = np.r_[0:mask_lo, mask_hi:N]
    noise_floor = (float(np.median(envelope[outside_idx]))
                   if outside_idx.size else float(np.median(envelope)))
    residual_peak = float(np.max(residual_masked))

    doublet_fit_failed = False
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
    """Walk left/right from peak to find event boundaries."""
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
    """Detect particle event boundaries in a 1D signal, multi-event capable."""
    N = len(signal)
    nyquist = fs / 2
    sig = signal - np.mean(signal)
    try:
        filtered = butter_bandpass_filter(sig, low_freq, high_freq, filter_order, fs)
    except Exception:
        return [], "broadband_filter_failed", False
    filtered = filtered - np.mean(filtered)

    amp_fft, freq_fft = FFT_calc(filtered, fs)
    amp_fft[0] = 0
    doppler_freq = freq_fft[np.argmax(amp_fft)]

    if doppler_freq < low_freq or doppler_freq > high_freq:
        return [], "doppler_outside_band", False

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
    smoothed = uniform_filter1d(envelope, size=smooth_window)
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

    noise_floor = float(np.percentile(smoothed, 25))
    x_data = np.arange(N, dtype=np.float64)
    events = []
    widths_result = peak_widths(smoothed, peaks, rel_height=0.5)
    estimated_widths = widths_result[0]

    for i, pk in enumerate(peaks):
        pk_height = float(smoothed[pk])
        if noise_floor > 0 and pk_height < local_snr_min * noise_floor:
            continue

        est_width = max(estimated_widths[i], 100)
        window_half = int(2.0 * est_width)
        win_lo = max(0, pk - window_half)
        win_hi = min(N, pk + window_half)
        local_x = x_data[win_lo:win_hi]
        local_env = envelope[win_lo:win_hi]

        try:
            p0 = [float(envelope[pk]), float(pk), float(est_width / 2.35)]
            popt, _ = curve_fit(gaussian, local_x, local_env, p0=p0, maxfev=5000)
            amp_fit, mean_fit, std_fit = popt
        except Exception:
            continue

        if amp_fit <= 0 or abs(std_fit) < 1:
            continue

        y_local = gaussian(x_data, amp_fit, mean_fit, abs(std_fit))
        threshold = threshold_frac * amp_fit

        peak_idx = int(np.clip(mean_fit, 0, N - 1))
        left_idx = peak_idx
        while left_idx > 0 and y_local[left_idx] >= threshold:
            left_idx -= 1
        right_idx = peak_idx
        while right_idx < N - 1 and y_local[right_idx] >= threshold:
            right_idx += 1

        width_frac = (right_idx - left_idx) / N
        if width_frac < 0.01 or width_frac > 0.50:
            continue
        edge_margin = 0.02 * N
        if left_idx < edge_margin and right_idx > N - edge_margin:
            continue

        inside_mean = float(np.mean(envelope[left_idx:right_idx]))
        outside = np.concatenate([envelope[:left_idx], envelope[right_idx:]])
        if outside.size > 0:
            tracking_ratio = inside_mean / max(float(np.mean(outside)), 1e-12)
            if tracking_ratio < tracking_ratio_min:
                continue

        events.append((left_idx, right_idx))

    if not events:
        return [], "all_peaks_rejected", False

    if len(events) > max_events:
        events_with_height = [
            (l, r, float(np.max(envelope[l:r]))) for l, r in events]
        events_with_height.sort(key=lambda x: -x[2])
        events = [(l, r) for l, r, _ in events_with_height[:max_events]]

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
    """Detect event boundaries using a time-frequency Doppler-band trace."""
    N = len(signal)
    nyquist = fs / 2
    sig = signal - np.mean(signal)
    try:
        filtered = butter_bandpass_filter(sig, low_freq, high_freq, filter_order, fs)
    except Exception:
        return [], "broadband_filter_failed", False
    filtered = filtered - np.mean(filtered)

    amp_fft, freq_fft = FFT_calc(filtered, fs)
    amp_fft[0] = 0
    doppler_freq = freq_fft[np.argmax(amp_fft)]

    if doppler_freq < low_freq or doppler_freq > high_freq:
        return [], "doppler_outside_band", False

    freqs, _times_frame, Sxx = spectrogram(
        filtered, fs=fs, nperseg=stft_nperseg,
        noverlap=stft_noverlap, window="hann", mode="psd",
    )
    band_mask = (
        (freqs >= max(doppler_freq - doppler_band_hz, 0))
        & (freqs <= doppler_freq + doppler_band_hz)
    )
    if not band_mask.any():
        return [], "doppler_band_empty", False

    P_d = Sxx[band_mask, :].sum(axis=0)
    hop = stft_nperseg - stft_noverlap

    total_mask = (freqs >= low_freq) & (freqs <= high_freq)
    if not total_mask.any():
        return [], "broadband_band_empty", False
    P_total = Sxx[total_mask, :].sum(axis=0) + 1e-12
    concentration = P_d / P_total

    P_max = float(P_d.max())
    if P_max <= 0:
        return [], "flat_doppler_band", False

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

    noise_floor = float(np.percentile(P_d, 25))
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
        if noise_floor > 0 and pk_height < local_snr_min * noise_floor:
            continue

        threshold = threshold_frac * pk_height
        left = f_pk
        while left > 0 and P_d[left] >= threshold:
            left -= 1
        right = f_pk
        while right < len(P_d) - 1 and P_d[right] >= threshold:
            right += 1

        c_mean = float(concentration[left:right + 1].mean())
        if c_mean < min_doppler_concentration:
            continue

        half_win = stft_nperseg // 2
        left_sample = max(0, int(left * hop + half_win))
        right_sample = min(N, int(right * hop + half_win))

        width_frac = (right_sample - left_sample) / N
        if width_frac < 0.01 or width_frac > 0.50:
            continue
        edge_margin = 0.02 * N
        if left_sample < edge_margin and right_sample > N - edge_margin:
            continue

        inside_mean = float(np.mean(envelope[left_sample:right_sample]))
        outside = np.concatenate([envelope[:left_sample], envelope[right_sample:]])
        if outside.size > 0:
            ratio = inside_mean / max(float(np.mean(outside)), 1e-12)
            if ratio < tracking_ratio_min:
                continue

        events.append((left_sample, right_sample))

    if not events:
        return [], "all_peaks_rejected", False

    if len(events) > max_events:
        events_with_height = [
            (l, r, float(P_d[int(round((l / hop + r / hop) / 2))]))
            for l, r in events
        ]
        events_with_height.sort(key=lambda x: -x[2])
        events = [(l, r) for l, r, _ in events_with_height[:max_events]]

    events.sort(key=lambda e: e[0])
    merged = [events[0]]
    for left, right in events[1:]:
        prev_left, prev_right = merged[-1]
        if left <= prev_right:
            merged[-1] = (prev_left, max(prev_right, right))
        else:
            merged.append((left, right))

    return merged, "", False


__all__ = [
    "FFT_calc",
    "_extract_boundary",
    "butter_bandpass_filter",
    "detect_events_v1",
    "detect_events_v2",
    "detect_events_v3",
    "gaussian",
]
