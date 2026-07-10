"""Signal-domain transforms applied at dataset-level (DataLoader workers).

Currently only ``AdaptiveBandpassDecimate`` is implemented — it ports the
P0 reference (P0/train.py:80-127) into the P1 package so DataLoader
worker subprocesses do not depend on a sibling-project import path.

The default ``native_length`` is 65 536 to match the long-sequence
detection dataset (``data/yolo/legacy/yolo_dataset_long/``, nseq=4); the original P0
default of 16 384 is preserved by passing it explicitly.
"""

from __future__ import annotations

import torch


class AdaptiveBandpassDecimate:
    """Bandpass + stride-decimate, single-pass, with dynamic anti-alias cutoff.

    Simulates what a lower-sample-rate ADC would capture: the upper cutoff is
    lowered to ``0.9 * Nyquist_post_decimation`` whenever the fixed 100 kHz
    passband upper bound would violate Nyquist after striding. The low cutoff
    is unchanged (5 kHz is well below any Nyquist we sweep).

    Parameters
    ----------
    target_length : int
        Desired signal length after decimation. Must divide ``native_length``
        exactly.
    native_length : int, default 65536
        Length of the input signal before decimation. The default matches the
        P1 long-sequence dataset (nseq=4 × 16384). Pass 16384 for the P0
        single-particle convention.
    native_fs_hz : float, default 2_000_000
        Native sampling frequency in Hz.
    low_khz : float, default 5.0
        Lower bandpass cutoff (kHz), always applied.
    high_khz_max : float, default 100.0
        Upper bandpass cutoff cap (kHz). The effective cutoff is
        ``min(high_khz_max, 0.9 * Nyquist_post_decimation)`` in kHz.
    chunk_length : int | None, default None
        Optional native-domain chunk length for concatenated signals. When set,
        filtering is applied independently per chunk before the strided
        decimation, preventing FFT-domain leakage across artificial joins.
    """

    def __init__(
        self,
        target_length: int,
        native_length: int = 65536,
        native_fs_hz: float = 2_000_000.0,
        low_khz: float = 5.0,
        high_khz_max: float = 100.0,
        chunk_length: int | None = None,
    ):
        if native_length % target_length != 0:
            raise ValueError(
                f"native_length ({native_length}) must be divisible by "
                f"target_length ({target_length}); integer stride required."
            )
        self.target_length = target_length
        self.native_length = native_length
        self.native_fs = float(native_fs_hz)
        self.decimate_factor = native_length // target_length
        if chunk_length is not None:
            chunk_length = int(chunk_length)
            if chunk_length <= 0:
                raise ValueError(f"chunk_length must be positive, got {chunk_length}")
            if native_length % chunk_length != 0:
                raise ValueError(
                    f"native_length ({native_length}) must be divisible by "
                    f"chunk_length ({chunk_length})."
                )
            if chunk_length % self.decimate_factor != 0:
                raise ValueError(
                    f"chunk_length ({chunk_length}) must be divisible by "
                    f"decimate_factor ({self.decimate_factor})."
                )
        self.chunk_length = chunk_length
        new_fs = self.native_fs / self.decimate_factor
        new_nyquist = new_fs / 2.0
        self.low_cutoff_hz = low_khz * 1000.0
        self.high_cutoff_hz = min(high_khz_max * 1000.0, 0.9 * new_nyquist)

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        if self.chunk_length is not None and self.chunk_length < signal.size(-1):
            if signal.size(-1) % self.chunk_length != 0:
                raise ValueError(
                    f"signal length ({signal.size(-1)}) must be divisible by "
                    f"chunk_length ({self.chunk_length})."
                )
            n_chunks = signal.size(-1) // self.chunk_length
            prefix = signal.shape[:-1]
            chunked = signal.reshape(*prefix, n_chunks, self.chunk_length)
            filtered = self._filter_and_stride(chunked)
            return filtered.reshape(*prefix, n_chunks * filtered.size(-1))
        return self._filter_and_stride(signal)

    def _filter_and_stride(self, signal: torch.Tensor) -> torch.Tensor:
        fft_signal = torch.fft.fft(signal)
        freqs = torch.fft.fftfreq(signal.size(-1), 1.0 / self.native_fs)
        freqs = freqs.to(device=signal.device)
        mask = (torch.abs(freqs) >= self.low_cutoff_hz) & (
            torch.abs(freqs) <= self.high_cutoff_hz
        )
        filtered = torch.fft.ifft(fft_signal * mask).real
        if self.decimate_factor > 1:
            filtered = filtered[..., :: self.decimate_factor]
        return filtered

    def __repr__(self) -> str:
        return (
            f"AdaptiveBandpassDecimate(target_length={self.target_length}, "
            f"native_length={self.native_length}, "
            f"chunk_length={self.chunk_length}, "
            f"factor={self.decimate_factor}, "
            f"passband=[{self.low_cutoff_hz/1e3:.1f}, "
            f"{self.high_cutoff_hz/1e3:.1f}] kHz)"
        )
