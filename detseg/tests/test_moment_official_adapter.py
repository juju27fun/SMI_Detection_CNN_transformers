from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn


class _FakeConfigs:
    d_model = 16
    patch_len = 4
    patch_stride_len = 4

    def getattr(self, name, default=None):
        return getattr(self, name, default)


class _FakeNormalizer(nn.Module):
    def forward(self, x, mask=None, mode="norm"):
        return x


class _FakeTokenizer(nn.Module):
    def __init__(self, patch_len: int = 4) -> None:
        super().__init__()
        self.patch_len = patch_len

    def forward(self, x):
        return x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)


class _FakePatchEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 16)

    def forward(self, x, mask=None):
        return self.proj(x)


class _FakeEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ff = nn.Linear(16, 16)

    def forward(self, inputs_embeds, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.ff(inputs_embeds))


class _FakeMoment(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.configs = _FakeConfigs()
        self.patch_len = 4
        self.normalizer = _FakeNormalizer()
        self.tokenizer = _FakeTokenizer()
        self.patch_embedding = _FakePatchEmbedding()
        self.encoder = _FakeEncoder()


def _fake_loader(*args, **kwargs):
    return _FakeMoment()


def test_moment_dense_tokens_exposes_unpooled_patch_sequence():
    from detseg.models.backbones.moment_official import moment_dense_tokens

    model = _FakeMoment()
    tokens = moment_dense_tokens(model, torch.randn(2, 1, 32))

    assert tokens.shape == (2, 16, 8)


def test_moment_official_detection_adapter_linear_probe(monkeypatch):
    import detseg.models.backbones.moment_official as adapter
    from detseg.models.detectors.detector import build_detector

    monkeypatch.setattr(adapter, "load_moment_official_model", _fake_loader)

    model = build_detector(
        "moment_official",
        num_classes=3,
        input_length=32,
        finetune_mode="linear_probe",
    )
    assert model.backbone.strides == (4, 8, 16)
    assert not any(p.requires_grad for p in model.backbone.encoder.parameters())
    model.train()
    assert model.backbone.training
    assert not model.backbone.encoder.training

    out = model(torch.randn(2, 1, 32))
    assert out.shape[0] == 2
    assert out.shape[1] == 1 + 3 + 2


def test_moment_official_detection_adapter_full_fcos(monkeypatch):
    import detseg.models.backbones.moment_official as adapter
    from detseg.models.detectors.detector import build_detector

    monkeypatch.setattr(adapter, "load_moment_official_model", _fake_loader)

    model = build_detector(
        "moment_official",
        num_classes=3,
        head="fcos",
        input_length=32,
        finetune_mode="full",
    )
    assert any(p.requires_grad for p in model.backbone.encoder.parameters())
    model.train()
    assert model.backbone.encoder.training

    out = model(torch.randn(2, 1, 32))
    assert set(out) == {"cls_logits", "bbox_preds", "centernesses"}
    assert len(out["cls_logits"]) == 3
