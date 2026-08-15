"""Decoding utilities: turn YOLO-1D head logits into intervals.

The dense interface deliberately keeps every YOLO cell.  It is used by causal
post-processing experiments where proposal geometry must be frozen before a
second classifier is applied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Tuple

import torch


@dataclass(frozen=True)
class DenseYoloBatch:
    """Decoded values for every YOLO cell in a batch.

    Invalid geometries are represented in-place and identified by ``valid``;
    no confidence threshold or NMS is applied by this representation.
    """

    cell_index: torch.Tensor  # (L',), int64
    objectness: torch.Tensor  # (B, L')
    boxes: torch.Tensor  # (B, L', 2), [left, right]
    class_probabilities: torch.Tensor  # (B, L', C)
    valid: torch.Tensor  # (B, L'), finite and strictly positive width

    @property
    def native_class_id(self) -> torch.Tensor:
        return self.class_probabilities.argmax(dim=-1)

    @property
    def native_score(self) -> torch.Tensor:
        return self.objectness * self.class_probabilities.max(dim=-1).values


@dataclass(frozen=True)
class SelectedYoloProposal:
    """One proposal retained after class-agnostic NMS."""

    cell_index: int
    objectness: float
    left: float
    right: float
    class_probabilities: tuple[float, ...]

    @property
    def native_class_id(self) -> int:
        return max(range(len(self.class_probabilities)), key=self.class_probabilities.__getitem__)

    @property
    def native_score(self) -> float:
        return self.objectness * self.class_probabilities[self.native_class_id]


def iou_1d(box_a: torch.Tensor, box_b: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Pairwise 1D IoU between two sets of boxes (each `(N, 2)` = [left, right])."""
    a_left = box_a[:, 0:1]
    a_right = box_a[:, 1:2]
    b_left = box_b[:, 0:1].T
    b_right = box_b[:, 1:2].T
    inter = torch.clamp(torch.minimum(a_right, b_right) - torch.maximum(a_left, b_left), min=0.0)
    area_a = torch.clamp(a_right - a_left, min=0.0)
    area_b = torch.clamp(b_right - b_left, min=0.0)
    union = area_a + area_b - inter
    return inter / (union + eps)


def nms_1d(
    boxes: torch.Tensor,    # (N, 2) = [left, right]
    scores: torch.Tensor,   # (N,)
    iou_threshold: float = 0.5,
) -> torch.Tensor:
    """Greedy NMS in 1D. Returns indices of kept boxes (sorted by score desc)."""
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    # Stable sorting makes equal-score proposals deterministic: the input cell
    # order is the tie-breaker.
    order = torch.argsort(scores, descending=True, stable=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = iou_1d(boxes[i:i + 1], boxes[rest]).squeeze(0)
        order = rest[ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def decode_dense_predictions(
    logits: torch.Tensor,
    input_length: int,
    stride: int,
    num_classes: int,
) -> DenseYoloBatch:
    """Decode all YOLO cells without score censoring or NMS.

    Only geometry validity is recorded.  Consumers may reject cells where
    ``valid`` is false, but must not silently turn this into a confidence gate.
    Coordinates remain in input samples.
    """
    if logits.ndim != 3:
        raise ValueError(f"Expected logits with shape (B, C, L'), got {tuple(logits.shape)}")
    if input_length <= 0:
        raise ValueError("input_length must be strictly positive")
    if stride <= 0:
        raise ValueError("stride must be strictly positive")
    if num_classes <= 0:
        raise ValueError("num_classes must be strictly positive")

    _, channels, cells = logits.shape
    expected_channels = 1 + num_classes + 2
    if channels != expected_channels:
        raise ValueError(f"Expected {expected_channels} channels, got {channels}")

    objectness = torch.sigmoid(logits[:, 0, :])
    class_probabilities = torch.softmax(
        logits[:, 1 : 1 + num_classes, :], dim=1
    ).transpose(1, 2)
    center_offset = torch.sigmoid(logits[:, 1 + num_classes, :])
    log_width = logits[:, 2 + num_classes, :]

    cell_index = torch.arange(cells, device=logits.device, dtype=torch.long)
    centers = (cell_index.to(logits.dtype).unsqueeze(0) + center_offset) * float(stride)
    widths = torch.exp(log_width.clamp(max=12.0))
    left = (centers - widths / 2.0).clamp(min=0.0, max=float(input_length))
    right = (centers + widths / 2.0).clamp(min=0.0, max=float(input_length))
    boxes = torch.stack((left, right), dim=-1)

    valid = (
        torch.isfinite(objectness)
        & torch.isfinite(class_probabilities).all(dim=-1)
        & torch.isfinite(boxes).all(dim=-1)
        & (right > left)
    )
    return DenseYoloBatch(
        cell_index=cell_index,
        objectness=objectness,
        boxes=boxes,
        class_probabilities=class_probabilities,
        valid=valid,
    )


def select_dense_predictions(
    dense: DenseYoloBatch,
    *,
    ranking: Literal["native", "objectness"],
    nms_iou: float = 0.5,
    max_per_signal: int = 50,
    min_ranking_score: float | None = None,
) -> List[List[SelectedYoloProposal]]:
    """Apply class-agnostic NMS to a dense batch.

    ``ranking='objectness'`` is the causal B1/R1 proposal policy.  Native class
    probabilities are carried through but never affect its geometry or order.
    """
    if ranking not in {"native", "objectness"}:
        raise ValueError(f"Unsupported ranking policy: {ranking}")
    if not 0.0 <= nms_iou <= 1.0:
        raise ValueError("nms_iou must be between 0 and 1")
    if max_per_signal < 0:
        raise ValueError("max_per_signal must be non-negative")

    # NMS is a small, branch-heavy post-processing step.  Keeping it on CUDA
    # would force one device synchronization per retained cell through
    # ``Tensor.item()``.  Copy the 512-cell batch once and perform the exact
    # same deterministic operations on CPU.
    objectness = dense.objectness.detach().cpu()
    boxes = dense.boxes.detach().cpu()
    class_probabilities = dense.class_probabilities.detach().cpu()
    valid = dense.valid.detach().cpu()
    cell_index = dense.cell_index.detach().cpu()
    ranking_scores = (
        objectness * class_probabilities.max(dim=-1).values
        if ranking == "native"
        else objectness
    )
    selected: List[List[SelectedYoloProposal]] = []
    for batch_index in range(objectness.shape[0]):
        mask = valid[batch_index].clone()
        if min_ranking_score is not None:
            mask &= ranking_scores[batch_index] > min_ranking_score
        valid_indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
        if valid_indices.numel() == 0:
            selected.append([])
            continue

        keep_local = nms_1d(
            boxes[batch_index, valid_indices],
            ranking_scores[batch_index, valid_indices],
            iou_threshold=nms_iou,
        )
        if max_per_signal and keep_local.numel() > max_per_signal:
            keep_local = keep_local[:max_per_signal]
        keep = valid_indices[keep_local]

        batch_proposals: List[SelectedYoloProposal] = []
        for index in keep.tolist():
            probabilities = class_probabilities[batch_index, index]
            batch_proposals.append(
                SelectedYoloProposal(
                    cell_index=int(cell_index[index].item()),
                    objectness=float(objectness[batch_index, index].item()),
                    left=float(boxes[batch_index, index, 0].item()),
                    right=float(boxes[batch_index, index, 1].item()),
                    class_probabilities=tuple(float(value) for value in probabilities.tolist()),
                )
            )
        selected.append(batch_proposals)
    return selected


def decode_predictions(
    logits: torch.Tensor,        # (B, 1+nc+2, L')
    input_length: int,
    stride: int,
    num_classes: int,
    score_thresh: float = 0.3,
    nms_iou: float = 0.5,
    max_per_signal: int = 50,
) -> List[List[Tuple[int, float, float, float]]]:
    """Convert raw head logits to a per-signal list of `(class_id, score, left, right)` boxes.

    Coordinates are in **input samples** (not normalized). Apply `score_thresh`
    to objectness * max-class-prob, then 1D NMS.
    """
    dense = decode_dense_predictions(logits, input_length, stride, num_classes)
    selected = select_dense_predictions(
        dense,
        ranking="native",
        nms_iou=nms_iou,
        max_per_signal=max_per_signal,
        min_ranking_score=score_thresh,
    )
    return [
        [
            (
                proposal.native_class_id,
                proposal.native_score,
                proposal.left,
                proposal.right,
            )
            for proposal in batch
        ]
        for batch in selected
    ]
