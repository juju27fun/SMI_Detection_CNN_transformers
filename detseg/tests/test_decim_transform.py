from __future__ import annotations

import torch

from detseg.data import AdaptiveBandpassDecimate


def test_chunked_decimation_matches_independent_segments() -> None:
    signal = torch.zeros(1, 16)
    signal[0, 2] = 1.0
    signal[0, 10] = -0.5

    chunked = AdaptiveBandpassDecimate(
        target_length=8,
        native_length=16,
        chunk_length=8,
        low_khz=0.0,
        high_khz_max=900.0,
    )
    per_segment = AdaptiveBandpassDecimate(
        target_length=4,
        native_length=8,
        low_khz=0.0,
        high_khz_max=900.0,
    )

    expected = torch.cat(
        [per_segment(signal[..., :8]), per_segment(signal[..., 8:])],
        dim=-1,
    )

    assert torch.allclose(chunked(signal), expected)


def test_chunked_decimation_validates_chunk_factor_alignment() -> None:
    try:
        AdaptiveBandpassDecimate(
            target_length=4,
            native_length=12,
            chunk_length=5,
        )
    except ValueError as exc:
        assert "native_length" in str(exc)
    else:
        raise AssertionError("Expected chunk_length/native_length validation")
