"""Regression tests for the P0 classification-model wrapper interfaces.

Three detection backbones wrap P0 modules via ``sys.path.insert``:

    - :class:`detseg.models.backbones.resnet1d_backbone.ResNet1DBackbone`
      wraps ``P0/models/resnet1d.py:ResNet1D``
    - :class:`detseg.models.backbones.inception1d_backbone.InceptionTime1DBackbone`
      wraps ``P0/models/inception1d.py:InceptionTime1D``
    - :class:`detseg.models.backbones.conv1d_gap_backbone.Conv1DGAPBackbone`
      wraps ``P0/models/conv1d_gap.py:Conv1DGAP``

If a P0 refactor silently renames a kwarg or breaks ``forward_features``,
these wrappers fail at *import* or *first forward* and the silent break
contaminates the whole detection benchmark. These tests exercise every
wrapper end-to-end so the breakage surfaces in CI.
"""

from __future__ import annotations

import sys
import traceback

import torch

from detseg.models.backbones import (
    Backbone1D,
    Conv1DGAPBackbone,
    InceptionTime1DBackbone,
    ResNet1DBackbone,
)

_WRAPPERS = [
    ("ResNet1DBackbone", ResNet1DBackbone, {}),
    ("InceptionTime1DBackbone", InceptionTime1DBackbone, {}),
    ("Conv1DGAPBackbone", Conv1DGAPBackbone, {}),
]


def _check_one(name: str, cls: type, kwargs: dict) -> None:
    bb = cls(**kwargs)
    assert isinstance(bb, Backbone1D), f"{name} is not a Backbone1D subclass"
    # Contract: strides and out_channels_per_level are tuples of equal length.
    assert len(bb.strides) == len(bb.out_channels_per_level), (
        f"{name}: strides ({bb.strides}) and out_channels_per_level "
        f"({bb.out_channels_per_level}) have different lengths"
    )
    assert len(bb.strides) >= 1
    # Contract: forward emits one tensor per level, shape (B, C_i, L/stride_i).
    x = torch.randn(1, 1, 16384)
    outs = bb(x)
    assert len(outs) == len(bb.strides), (
        f"{name}: forward emitted {len(outs)} tensors but declared "
        f"{len(bb.strides)} pyramid levels"
    )
    for i, o in enumerate(outs):
        assert o.dim() == 3, f"{name}: level {i} is not 3D (got {o.shape})"
        assert o.shape[0] == 1
        assert o.shape[1] == bb.out_channels_per_level[i], (
            f"{name}: level {i} channels {o.shape[1]} != "
            f"declared {bb.out_channels_per_level[i]}"
        )
        expected_L = 16384 // bb.strides[i]
        # Some P0 modules inflate length by 1 when kernel is even; accept +-1.
        assert abs(o.shape[-1] - expected_L) <= 1, (
            f"{name}: level {i} length {o.shape[-1]} far from "
            f"expected {expected_L} (stride={bb.strides[i]})"
        )


def test_resnet1d_wrapper_still_importable_and_callable():
    _check_one("ResNet1DBackbone", ResNet1DBackbone, {})


def test_inception1d_wrapper_still_importable_and_callable():
    _check_one("InceptionTime1DBackbone", InceptionTime1DBackbone, {})


def test_conv1d_gap_wrapper_still_importable_and_callable():
    _check_one("Conv1DGAPBackbone", Conv1DGAPBackbone, {})


def test_swin1d_forward_with_droppath_layerscale_rpb() -> None:
    """Smoke test for the enriched Swin-1D backbone.

    Verifies:
    1. Forward produces 3 feature maps.
    2. Shapes match declared strides (8/16/32) at 256 channels.
    3. All outputs are finite.
    4. Inference mode is deterministic (two consecutive forwards are equal).
    5. Train mode is stochastic (DropPath fires: two forwards differ).
    6. Parameter count is in a reasonable range (1M -- 5M for defaults).
    """
    from detseg.models.backbones import Swin1DBackbone

    model = Swin1DBackbone(drop_path_rate=0.1)
    x = torch.randn(2, 1, 16384)  # B=2 to exercise per-sample DropPath

    # --- 1 & 2: Forward shape check (training mode) ---
    model.train()
    feats = model(x)
    assert isinstance(feats, list) and len(feats) == 3, (
        f"Expected 3 feature maps, got {len(feats)}"
    )
    expected_shapes = [(2, 256, 2048), (2, 256, 1024), (2, 256, 512)]
    for i, (f, expected) in enumerate(zip(feats, expected_shapes)):
        assert tuple(f.shape) == expected, (
            f"Level {i}: expected shape {expected}, got {tuple(f.shape)}"
        )

    # --- 3: All outputs must be finite ---
    for i, f in enumerate(feats):
        assert torch.isfinite(f).all(), f"Level {i} contains non-finite values"

    # --- 4: Inference-mode determinism ---
    # Switch to inference/eval mode: DropPath becomes identity.
    model.eval()
    with torch.no_grad():
        out_a = model(x)
        out_b = model(x)
    for i, (a, b) in enumerate(zip(out_a, out_b)):
        assert torch.equal(a, b), (
            f"Eval forward non-deterministic at level {i}"
        )

    # --- 5: Train mode stochasticity ---
    # DropPath should make two consecutive forwards differ.
    # Use no_grad to isolate the stochastic masking from gradient bookkeeping.
    model.train()
    with torch.no_grad():
        t1 = model(x)
        t2 = model(x)
    any_diff = any(not torch.equal(a, b) for a, b in zip(t1, t2))
    assert any_diff, (
        "DropPath appears inactive in train mode: two consecutive forwards "
        "produced identical outputs. Check DropPath.forward and drop_path_rate."
    )

    # --- 6: Parameter count sanity check ---
    n_params = sum(p.numel() for p in model.parameters())
    assert 1_000_000 <= n_params <= 5_000_000, (
        f"Parameter count {n_params:,} outside expected range [1M, 5M]"
    )


if __name__ == "__main__":
    tests = [
        test_resnet1d_wrapper_still_importable_and_callable,
        test_inception1d_wrapper_still_importable_and_callable,
        test_conv1d_gap_wrapper_still_importable_and_callable,
        test_swin1d_forward_with_droppath_layerscale_rpb,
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
