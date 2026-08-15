from __future__ import annotations

import torch

from detseg.train_detection import remap_targets_class_agnostic


def test_class_agnostic_remap_preserves_geometry_and_input() -> None:
    original = torch.tensor([[2.0, 0.25, 0.10], [1.0, 0.75, 0.20]])
    empty = torch.empty((0, 3))

    remapped = remap_targets_class_agnostic([original, empty])

    assert torch.equal(remapped[0][:, 0], torch.zeros(2))
    assert torch.equal(remapped[0][:, 1:], original[:, 1:])
    assert torch.equal(original[:, 0], torch.tensor([2.0, 1.0]))
    assert remapped[1].shape == (0, 3)
    assert remapped[0].data_ptr() != original.data_ptr()
