from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest

from detseg.export_predictions import (
    _infer_checkpoint_decim_factor,
    _validate_checkpoint_runtime_args,
)


def _args(
    *,
    checkpoint: str = "conv1d_gap-yolo-D16-seed42-run42_best.pth",
    decim_factor: int = 16,
    final_stride: int = 32,
    allow: bool = False,
) -> Namespace:
    return Namespace(
        checkpoint=Path(checkpoint),
        backbone="conv1d_gap",
        decim_factor=decim_factor,
        final_stride=final_stride,
        allow_checkpoint_parameter_mismatch=allow,
    )


def test_infer_checkpoint_decim_factor_from_d_suffix():
    assert _infer_checkpoint_decim_factor(Path("conv1d_gap-yolo-D16-seed42.pth")) == 16
    assert _infer_checkpoint_decim_factor(Path("conv1d_gap-yolo-seed42.pth")) is None


def test_d16_checkpoint_rejects_wrong_decim_factor_and_stride():
    with pytest.raises(ValueError, match="decim_factor=16"):
        _validate_checkpoint_runtime_args(_args(decim_factor=1, final_stride=16))


def test_d16_checkpoint_accepts_project_runtime_parameters():
    assert _validate_checkpoint_runtime_args(_args(decim_factor=16, final_stride=32)) == []


def test_d16_checkpoint_mismatch_can_be_explicitly_bypassed():
    warnings = _validate_checkpoint_runtime_args(
        _args(decim_factor=1, final_stride=16, allow=True)
    )
    assert len(warnings) == 2
    assert "decim_factor=16" in warnings[0]
