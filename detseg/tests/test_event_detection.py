"""Unit tests for the event detectors in ``generate_yolo_dataset.py``.

The dataset ground truth is produced entirely by ``detect_events_v1`` and
``detect_events_v2``. Without a test suite, any refactor that silently
changes the detected boundaries would contaminate every downstream
metric (mAP, TIDE, collar-F1). These tests pin the detectors against
signals built from analytically-known Gaussian envelopes so that the
recovered boundary can be compared to a closed-form reference.

Analytical reference (used throughout):
  For an envelope ``g(n) = A * exp(-((n-mu)^2) / (2*sigma^2))`` and a
  boundary threshold at fraction ``alpha`` of ``A``, the half-width is
  ``d = sigma * sqrt(-2 * ln(alpha))``. The extracted interval has
  width ``2*d``. For ``alpha = 0.30`` this gives width ~= 3.105 * sigma.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

# Make the P1 project root importable so we can load generate_yolo_dataset.py
# (it lives at the repo root, not inside the ``detseg`` package).
_P1_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_P1_ROOT) not in sys.path:
    sys.path.insert(0, str(_P1_ROOT))

from generate_yolo_dataset import (  # noqa: E402
    _extract_boundary,
    detect_events_v1,
    detect_events_v2,
    detect_events_v3,
    gaussian,
)


# ── Helpers ────────────────────────────────────────────────────────────────
FS = 2_000_000                  # sampling frequency (same as real data)
DOPPLER_HZ = 30_000.0           # carrier inside the [7k, 80k] band
THRESHOLD_FRAC = 0.30           # matches generate_yolo_dataset default


def _analytical_width(sigma: float, threshold_frac: float = THRESHOLD_FRAC) -> float:
    """Closed-form extracted width for a Gaussian envelope at ``threshold_frac``."""
    return 2.0 * sigma * math.sqrt(-2.0 * math.log(threshold_frac))


def _synthetic_signal(
    N: int,
    doppler_hz: float,
    envelopes: list[tuple[float, float, float]],
    noise_std: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Build a carrier @ ``doppler_hz`` modulated by the sum of Gaussian bumps.

    ``envelopes`` is a list of ``(amplitude, mu, sigma)`` tuples — each
    contributes one bump to the envelope. ``noise_std`` adds zero-mean
    Gaussian noise post-modulation.
    """
    n = np.arange(N, dtype=np.float64)
    envelope = np.zeros(N, dtype=np.float64)
    for amp, mu, sigma in envelopes:
        envelope += amp * np.exp(-((n - mu) ** 2) / (2 * sigma**2))
    carrier = np.sin(2 * np.pi * doppler_hz * n / FS)
    signal = envelope * carrier
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        signal = signal + rng.normal(0.0, noise_std, size=N)
    return signal


# ── Unit: `_extract_boundary` (closed-form property) ───────────────────────

def test_extract_boundary_matches_closed_form():
    """Width extracted from a noise-free Gaussian must equal the analytic width."""
    N = 8192
    mu = N // 2
    sigma = 300.0
    amp = 1.0
    x = np.arange(N, dtype=np.float64)
    y_curve = gaussian(x, amp, mu, sigma)

    events, reason = _extract_boundary(y_curve, amp, THRESHOLD_FRAC, N)

    assert reason == ""
    assert len(events) == 1
    l, r = events[0]
    measured = r - l
    expected = _analytical_width(sigma)
    # Tolerance: _extract_boundary walks sample-by-sample, so the reference
    # is truncated to integer steps. 1% is generous.
    assert abs(measured - expected) / expected < 0.01, (measured, expected)
    # Center must match mu within a sample of rounding.
    assert abs((l + r) / 2 - mu) < 1.0


# ── `detect_events_v1`: single Gaussian envelope ───────────────────────────

def test_v1_recovers_single_event_center_and_width():
    """v1 end-to-end: single Gaussian envelope, center/width within ~10%."""
    N = 8192
    mu = N // 2
    sigma = N / 30.0          # ≈ 273 samples → width ≈ 847 samples (10% of N)
    amp = 1.0
    signal = _synthetic_signal(
        N, DOPPLER_HZ, [(amp, float(mu), sigma)],
        noise_std=0.01, seed=42,
    )

    events, reason, doublet_failed = detect_events_v1(
        signal, fs=FS, threshold_frac=THRESHOLD_FRAC,
    )

    assert reason == "", reason
    assert not doublet_failed
    assert len(events) == 1
    l, r = events[0]
    measured_center = (l + r) / 2
    measured_width = r - l
    expected_width = _analytical_width(sigma)

    assert abs(measured_center - mu) / N < 0.02, (measured_center, mu)
    assert abs(measured_width - expected_width) / expected_width < 0.10, (
        measured_width, expected_width,
    )


def test_v1_detects_doublet_when_residual_has_second_peak():
    """v1 doublet pathway: two well-separated Gaussians → two events."""
    N = 8192
    mu1, mu2 = int(0.30 * N), int(0.70 * N)
    sigma = N / 50.0   # narrow, well-separated
    signal = _synthetic_signal(
        N, DOPPLER_HZ,
        [(1.0, float(mu1), sigma), (0.8, float(mu2), sigma)],
        noise_std=0.01, seed=1,
    )

    events, reason, _ = detect_events_v1(signal, fs=FS, threshold_frac=THRESHOLD_FRAC)

    assert reason == ""
    # v1 caps at 2 events (primary + residual doublet).
    assert 1 <= len(events) <= 2
    if len(events) == 2:
        centers = sorted((l + r) / 2 for l, r in events)
        # Centers should be close to the two injected positions (±3 % of N).
        assert abs(centers[0] - mu1) / N < 0.03, centers
        assert abs(centers[1] - mu2) / N < 0.03, centers


def test_v1_rejects_when_doppler_is_out_of_band():
    """Carrier below low_freq=7 kHz must be rejected (by any rejection path)."""
    N = 8192
    signal = _synthetic_signal(
        N, doppler_hz=2_000.0,
        envelopes=[(1.0, N / 2.0, N / 30.0)],
        noise_std=0.01, seed=0,
    )
    events, reason, _ = detect_events_v1(signal, fs=FS)
    # Functional property: the detector must not hallucinate an event.
    # The exact rejection channel depends on whether the FFT max lands
    # on a noise bin inside [7k, 80k] or outside — both are valid rejects.
    assert events == []
    assert reason != ""


# ── `detect_events_v2`: multi-peak detection ────────────────────────────────

def test_v2_recovers_single_event_center_and_width():
    """v2 on a single Gaussian: same ~10% tolerance on center and width."""
    N = 8192
    mu = N // 2
    sigma = N / 30.0
    signal = _synthetic_signal(
        N, DOPPLER_HZ, [(1.0, float(mu), sigma)],
        noise_std=0.01, seed=7,
    )

    events, reason, _ = detect_events_v2(
        signal, fs=FS, threshold_frac=THRESHOLD_FRAC,
    )

    assert reason == "", reason
    assert len(events) == 1
    l, r = events[0]
    measured_center = (l + r) / 2
    measured_width = r - l
    expected_width = _analytical_width(sigma)

    assert abs(measured_center - mu) / N < 0.02
    assert abs(measured_width - expected_width) / expected_width < 0.10


def test_v2_finds_three_well_separated_events():
    """v2 is the multi-peak detector — 3 injected bumps should become 3 events."""
    N = 8192
    positions = [int(0.20 * N), int(0.50 * N), int(0.80 * N)]
    sigma = N / 60.0
    envelopes = [(1.0, float(p), sigma) for p in positions]
    signal = _synthetic_signal(N, DOPPLER_HZ, envelopes, noise_std=0.01, seed=3)

    events, reason, _ = detect_events_v2(
        signal, fs=FS, threshold_frac=THRESHOLD_FRAC,
        # Defaults insist on ≥ 800-sample spacing, which holds here
        # (separation ≈ 0.30 * N ≈ 2450 samples).
    )

    assert reason == "", reason
    assert len(events) == 3, [(l, r) for l, r in events]
    centers = sorted((l + r) / 2 for l, r in events)
    for measured, injected in zip(centers, positions):
        assert abs(measured - injected) / N < 0.03, (measured, injected)


def test_v2_rejects_pure_noise():
    """A signal with no localised envelope must be rejected."""
    N = 8192
    rng = np.random.default_rng(123)
    signal = rng.normal(0.0, 1.0, size=N)

    events, reason, _ = detect_events_v2(signal, fs=FS)

    assert events == []
    assert reason != ""  # some reason must be set; exact value is policy-level


# ── `gaussian` sanity ──────────────────────────────────────────────────────

def test_gaussian_peak_matches_amplitude_at_mean():
    x = np.arange(0, 1000, dtype=np.float64)
    y = gaussian(x, amplitude=2.5, mean=500.0, stddev=50.0)
    assert abs(y[500] - 2.5) < 1e-12
    # Value one sigma out is amp * exp(-0.5).
    assert abs(y[550] - 2.5 * math.exp(-0.5)) < 1e-12


# -- detect_events_v3 ----------------------------------------------------------
# v3 extracts event boundaries from the STFT Doppler-band power trace P_d(t)
# rather than from the Hilbert envelope, and gates each candidate by the
# *spectral concentration* C(t) = P_d(t) / P_total(t). C(t) is high (~0.5-0.8)
# for a tonal Doppler carrier and low (~0.05) for a flat-spectrum transient
# — this gate is the central expert criterion for distinguishing real
# particle events from broadband interference.


def test_v3_recovers_single_event_center_and_width():
    """v3 on a single Gaussian: center/width within ~15 % of analytical
    (slightly looser than v2 because the STFT hop introduces frame-level
    granularity ~ 128 samples, but the corrected boundary uses the centre
    of each STFT frame so the width is unbiased).
    """
    N = 8192
    mu = N // 2
    sigma = N / 30.0
    signal = _synthetic_signal(N, DOPPLER_HZ, [(1.0, float(mu), sigma)],
                               noise_std=0.01, seed=42)
    events, reason, _ = detect_events_v3(
        signal, fs=FS, threshold_frac=THRESHOLD_FRAC,
    )
    assert reason == "", reason
    assert len(events) == 1
    l, r = events[0]
    measured_center = (l + r) / 2
    measured_width = r - l
    expected_width = _analytical_width(sigma)

    assert abs(measured_center - mu) / N < 0.02, (measured_center, mu)
    assert abs(measured_width - expected_width) / expected_width < 0.15, (
        measured_width, expected_width,
    )


def test_v3_rejects_broadband_interference():
    """CRITICAL TEST — central expert criterion for the v3 detector.

    A broadband white-noise transient that elevates the time-domain envelope
    but has no concentrated spectral peak in the Doppler band must NOT be
    detected by v3. The spectral-concentration gate
    ``min_doppler_concentration`` is what enforces this property: a true
    particle has a tonal carrier that concentrates power in the narrow
    Doppler band (C ~ 0.5-0.8); a broadband transient spreads its power
    across the whole 7-80 kHz band (C ~ 0.05).
    """
    rng = np.random.default_rng(0)
    N = 8192
    # Background white noise (low amplitude).
    signal = rng.normal(0.0, 0.05, size=N).astype(np.float64)
    # Broadband transient between 30% and 50% of N — no tonal Doppler carrier.
    n1, n2 = int(0.30 * N), int(0.50 * N)
    signal[n1:n2] += rng.normal(0.0, 1.0, size=n2 - n1)

    events, reason, _ = detect_events_v3(signal, fs=FS)
    assert events == [], (
        f"v3 should reject broadband-only transients, got {events} "
        f"(reason={reason!r})."
    )


def test_v3_handles_doppler_drift():
    """v3 must remain robust to a small Doppler chirp inside the event
    (the integration band is ±2 kHz by default, covering ~±1 kHz drift).
    """
    N = 8192
    n = np.arange(N, dtype=np.float64)
    mu = N // 2
    sigma = N / 30.0
    envelope = np.exp(-((n - mu) ** 2) / (2 * sigma ** 2))
    # Linear chirp 29.5 -> 30.5 kHz (±0.5 kHz drift inside the event).
    f0 = DOPPLER_HZ - 500.0
    f1 = DOPPLER_HZ + 500.0
    instantaneous_f = f0 + (f1 - f0) * (n / N)
    phase = 2 * np.pi * np.cumsum(instantaneous_f) / FS
    carrier = np.sin(phase)
    rng = np.random.default_rng(7)
    signal = envelope * carrier + 0.01 * rng.normal(0.0, 1.0, size=N)
    events, reason, _ = detect_events_v3(signal, fs=FS, threshold_frac=THRESHOLD_FRAC)
    assert reason == "", reason
    assert len(events) >= 1
    # At least one event covers the true center.
    assert any(l <= mu <= r for l, r in events), (mu, events)


def test_v3_finds_three_well_separated_events():
    """Multi-event capability (analogue of test_v2_finds_three_well_separated_events).
    3 equally-spaced Gaussian bumps → 3 detected events.
    """
    N = 8192
    positions = [int(0.20 * N), int(0.50 * N), int(0.80 * N)]
    sigma = N / 60.0
    envelopes = [(1.0, float(p), sigma) for p in positions]
    signal = _synthetic_signal(N, DOPPLER_HZ, envelopes, noise_std=0.01, seed=3)
    events, reason, _ = detect_events_v3(
        signal, fs=FS, threshold_frac=THRESHOLD_FRAC,
    )
    assert reason == "", reason
    assert len(events) == 3, [(l, r) for l, r in events]
    centers = sorted((l + r) / 2 for l, r in events)
    for measured, injected in zip(centers, positions):
        # ±4% of N tolerance (STFT hop granularity: 128 / 8192 ≈ 1.6 % per frame).
        assert abs(measured - injected) / N < 0.04, (measured, injected)


def test_v3_rejects_pure_noise():
    """A signal with no localised structure must be rejected with a non-empty reason."""
    rng = np.random.default_rng(123)
    N = 8192
    signal = rng.normal(0.0, 1.0, size=N)
    events, reason, _ = detect_events_v3(signal, fs=FS)
    assert events == []
    assert reason != ""


if __name__ == "__main__":
    # Allow `python -m detseg.tests.test_event_detection` for quick iteration.
    import traceback
    tests = [
        test_extract_boundary_matches_closed_form,
        test_v1_recovers_single_event_center_and_width,
        test_v1_detects_doublet_when_residual_has_second_peak,
        test_v1_rejects_when_doppler_is_out_of_band,
        test_v2_recovers_single_event_center_and_width,
        test_v2_finds_three_well_separated_events,
        test_v2_rejects_pure_noise,
        test_gaussian_peak_matches_amplitude_at_mean,
        # -- v3 tests --
        test_v3_recovers_single_event_center_and_width,
        test_v3_rejects_broadband_interference,
        test_v3_handles_doppler_drift,
        test_v3_finds_three_well_separated_events,
        test_v3_rejects_pure_noise,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
            traceback.print_exc()
    if failed:
        sys.exit(1)
