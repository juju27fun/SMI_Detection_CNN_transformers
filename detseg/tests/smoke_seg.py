"""Build-verification smoke test for the 4 segmentation models.

For each segmenter:
- Build the model and print parameter count.
- Forward pass on `torch.randn(2, 1, 16384)`.
- Check the output shape is `(2, 4, 16384)` (or list-of-such for MS-TCN++).
- Compute SegLoss against a fake mask, run `.backward()`, assert no NaN.

Runs on CPU in <30 s. Invoke via `python -m detseg.tests.smoke_seg`.
"""

from __future__ import annotations

import torch

from detseg.losses import SegLoss
from detseg.models import build_segmenter

NUM_CLASSES = 4
LENGTH = 16384
BATCH = 2

MODELS = ["phasenet", "ecg_delnet", "ed_tcn", "ms_tcn"]


def _smoke_one(name: str) -> None:
    print(f"\n[{name}]")
    model = build_segmenter(name, num_classes=NUM_CLASSES)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  params={n_params:,}")

    signal = torch.randn(BATCH, 1, LENGTH)
    mask = torch.randint(0, NUM_CLASSES, (BATCH, LENGTH), dtype=torch.long)

    # ── Eval mode forward (always returns a single tensor) ──
    model.train(False)
    with torch.no_grad():
        out_eval = model(signal)
    assert isinstance(out_eval, torch.Tensor), \
        f"{name} eval-mode output should be a Tensor, got {type(out_eval)}"
    assert out_eval.shape == (BATCH, NUM_CLASSES, LENGTH), \
        f"{name} eval-mode shape {tuple(out_eval.shape)} != {(BATCH, NUM_CLASSES, LENGTH)}"
    print(f"  eval forward: shape={tuple(out_eval.shape)} OK")

    # ── Train mode forward + loss + backward ──
    model.train(True)
    out_train = model(signal)
    if isinstance(out_train, list):
        for i, t in enumerate(out_train):
            assert t.shape == (BATCH, NUM_CLASSES, LENGTH), \
                f"{name} stage {i} shape {tuple(t.shape)} != {(BATCH, NUM_CLASSES, LENGTH)}"
        print(f"  train forward: list of {len(out_train)} stages OK")
    else:
        assert out_train.shape == (BATCH, NUM_CLASSES, LENGTH), \
            f"{name} train-mode shape {tuple(out_train.shape)} != {(BATCH, NUM_CLASSES, LENGTH)}"
        print(f"  train forward: shape={tuple(out_train.shape)} OK")

    loss_fn = SegLoss(num_classes=NUM_CLASSES)
    total, parts = loss_fn(out_train, mask)
    assert torch.isfinite(total), f"{name} loss is non-finite: {total.item()}"
    print(
        f"  loss: total={parts['loss/total']:.4f} "
        f"ce={parts['loss/ce']:.4f} dice={parts['loss/dice']:.4f} "
        f"tmse={parts['loss/tmse']:.4f}"
    )

    total.backward()

    # Verify at least one parameter has a non-NaN gradient.
    has_grad = False
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), \
                f"{name} produced NaN/Inf gradients"
            has_grad = True
    assert has_grad, f"{name} produced no gradients at all"
    print(f"  backward: gradients OK")


def main() -> None:
    torch.manual_seed(0)
    for name in MODELS:
        _smoke_one(name)
    print("\nAll segmentation smoke tests passed.")


if __name__ == "__main__":
    main()
