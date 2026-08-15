from __future__ import annotations

import torch

from detseg.data.confidence_detection import ConfidenceTarget
from detseg.losses import ConfidenceYolo1DLoss, Yolo1DLoss


def _target(*, box_weight: float = 1.0) -> ConfidenceTarget:
    return ConfidenceTarget(
        targets=torch.tensor([[1.0, 0.30, 0.10]]),
        weights=torch.tensor([[1.0, 1.0, 1.0, box_weight]]),
        objectness_policy="positive_cells_only", source_id="trace",
    )


def test_unknown_cells_receive_no_gradient() -> None:
    logits = torch.zeros((1, 6, 8), requires_grad=True)
    loss, parts = ConfidenceYolo1DLoss(3)(logits, [_target()], input_length=256, stride=32)
    loss.backward()
    positive_cell = 2
    unknown = [cell for cell in range(8) if cell != positive_cell]
    assert torch.equal(logits.grad[0, 0, unknown], torch.zeros(len(unknown)))
    assert parts["n_ignored_obj_cells"] == 7


def test_zero_box_weight_masks_width_but_keeps_center_gradient() -> None:
    logits = torch.zeros((1, 6, 8), requires_grad=True)
    loss, parts = ConfidenceYolo1DLoss(3)(logits, [_target(box_weight=0.0)], input_length=256, stride=32)
    loss.backward()
    assert parts["loss/box"] == 0.0
    assert logits.grad[0, 5, 2] == 0
    assert logits.grad[0, 4, 2] != 0


def test_all_cells_negative_supervises_background() -> None:
    empty = ConfidenceTarget(
        targets=torch.empty((0, 3)), weights=torch.empty((0, 4)),
        objectness_policy="all_cells_negative", source_id="empty",
    )
    logits = torch.zeros((1, 6, 8), requires_grad=True)
    loss, parts = ConfidenceYolo1DLoss(3)(logits, [empty], input_length=256, stride=32)
    loss.backward()
    assert parts["n_ignored_obj_cells"] == 0
    assert torch.all(logits.grad[0, 0] > 0)


def test_legacy_loss_is_bit_identical_on_repeated_evaluation() -> None:
    torch.manual_seed(7)
    logits = torch.randn((1, 6, 8))
    targets = [torch.tensor([[1.0, 0.25, 0.10]])]
    legacy = Yolo1DLoss(3)
    first = legacy(logits, targets, input_length=256, stride=32)
    second = legacy(logits, targets, input_length=256, stride=32)
    assert torch.equal(first[0], second[0])
    assert first[1] == second[1]
