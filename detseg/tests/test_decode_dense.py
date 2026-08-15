from __future__ import annotations

import math

import pytest
import torch

from detseg.metrics.decode import (
    decode_dense_predictions,
    decode_predictions,
    select_dense_predictions,
)


def _logits(*, cells: int = 4, classes: int = 3) -> torch.Tensor:
    logits = torch.zeros((1, 1 + classes + 2, cells), dtype=torch.float32)
    logits[:, 0, :] = torch.tensor([4.0, 3.0, 2.0, 1.0])[:cells]
    logits[:, 1 : 1 + classes, :] = torch.tensor(
        [
            [3.0, 1.0, 0.0, 2.0],
            [0.0, 3.0, 1.0, 0.0],
            [1.0, 0.0, 3.0, 1.0],
        ]
    )[:, :cells]
    logits[:, 1 + classes, :] = 0.0
    logits[:, 2 + classes, :] = math.log(2.0)
    return logits


def test_dense_decoder_preserves_every_cell_without_confidence_gate() -> None:
    dense = decode_dense_predictions(_logits(), input_length=16, stride=4, num_classes=3)

    assert dense.cell_index.tolist() == [0, 1, 2, 3]
    assert dense.objectness.shape == (1, 4)
    assert dense.boxes.shape == (1, 4, 2)
    assert dense.class_probabilities.shape == (1, 4, 3)
    assert dense.valid.tolist() == [[True, True, True, True]]
    assert torch.allclose(dense.class_probabilities.sum(dim=-1), torch.ones((1, 4)))


def test_dense_decoder_marks_nonfinite_and_zero_width_geometries_invalid() -> None:
    logits = _logits()
    logits[0, -1, 0] = float("-inf")
    logits[0, -2, 1] = float("nan")

    dense = decode_dense_predictions(logits, input_length=16, stride=4, num_classes=3)

    assert dense.valid.tolist() == [[False, False, True, True]]


def test_objectness_ranked_nms_is_independent_of_native_class_probabilities() -> None:
    logits = _logits(cells=2)
    logits[0, -1, :] = math.log(8.0)
    first = decode_dense_predictions(logits, input_length=16, stride=4, num_classes=3)
    selected_first = select_dense_predictions(
        first, ranking="objectness", nms_iou=0.5, max_per_signal=20
    )[0]

    logits[:, 1:4, :] = torch.flip(logits[:, 1:4, :], dims=(1,)) * 7.0
    second = decode_dense_predictions(logits, input_length=16, stride=4, num_classes=3)
    selected_second = select_dense_predictions(
        second, ranking="objectness", nms_iou=0.5, max_per_signal=20
    )[0]

    geometry_first = [(p.cell_index, p.left, p.right) for p in selected_first]
    geometry_second = [(p.cell_index, p.left, p.right) for p in selected_second]
    assert geometry_first == geometry_second


def test_objectness_policy_keeps_at_most_twenty_without_score_censoring() -> None:
    logits = torch.zeros((1, 6, 32), dtype=torch.float32)
    logits[:, 0, :] = -100.0
    logits[:, -1, :] = math.log(1.0)
    dense = decode_dense_predictions(logits, input_length=128, stride=4, num_classes=3)

    selected = select_dense_predictions(
        dense, ranking="objectness", nms_iou=0.5, max_per_signal=20
    )[0]

    assert len(selected) == 20
    assert [proposal.cell_index for proposal in selected] == list(range(20))


def test_legacy_decoder_matches_dense_native_selection() -> None:
    logits = _logits()
    legacy = decode_predictions(
        logits,
        input_length=16,
        stride=4,
        num_classes=3,
        score_thresh=0.2,
        nms_iou=0.5,
        max_per_signal=50,
    )
    dense = decode_dense_predictions(logits, input_length=16, stride=4, num_classes=3)
    selected = select_dense_predictions(
        dense,
        ranking="native",
        nms_iou=0.5,
        max_per_signal=50,
        min_ranking_score=0.2,
    )
    projected = [
        [(p.native_class_id, p.native_score, p.left, p.right) for p in batch]
        for batch in selected
    ]

    assert legacy == projected


@pytest.mark.parametrize("ranking", ["class", "score", ""])
def test_dense_selector_rejects_unknown_ranking(ranking: str) -> None:
    dense = decode_dense_predictions(_logits(), input_length=16, stride=4, num_classes=3)
    with pytest.raises(ValueError, match="Unsupported ranking"):
        select_dense_predictions(dense, ranking=ranking)  # type: ignore[arg-type]
