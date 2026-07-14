from __future__ import annotations

import torch.nn as nn

from detseg.training_policies import family_lr_groups


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.ModuleDict(
            {
                "self_attention": nn.Linear(4, 4),
                "feed_forward": nn.Linear(4, 4),
                "layer_norm": nn.LayerNorm(4),
            }
        )
        self.projection = nn.Linear(4, 4)


class _MomentDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _Backbone()
        self.head = nn.Linear(4, 2)


def test_all_pretrained_moment_encoder_parameters_use_transformer_lr() -> None:
    model = _MomentDetector()
    groups = family_lr_groups(
        model,
        lr_cnn=2e-3,
        lr_transformer=1e-5,
        weight_decay=1e-4,
    )
    by_family = {group["_family"]: group for group in groups}
    transformer_ids = {id(param) for param in by_family["transformer"]["params"]}
    cnn_ids = {id(param) for param in by_family["cnn"]["params"]}

    assert by_family["transformer"]["lr"] == 1e-5
    assert by_family["cnn"]["lr"] == 2e-3
    assert {
        id(param) for param in model.backbone.encoder.parameters()
    } <= transformer_ids
    assert {
        id(param) for param in model.backbone.projection.parameters()
    } <= cnn_ids
    assert {id(param) for param in model.head.parameters()} <= cnn_ids
    assert transformer_ids.isdisjoint(cnn_ids)
