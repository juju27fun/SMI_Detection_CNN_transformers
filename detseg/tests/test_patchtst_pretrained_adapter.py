from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn


class _FakeConfig:
    d_model = 16
    patch_stride = 4
    patch_length = 4
    context_length = 32


class _FakePatchTST(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = _FakeConfig()
        self.proj = nn.Linear(4, 16)

    def forward(self, past_values: torch.Tensor):
        batch, length, _ = past_values.shape
        patches = past_values.view(batch, length // 4, 4)
        return SimpleNamespace(last_hidden_state=self.proj(patches))


def _fake_loader(*args, **kwargs):
    report = SimpleNamespace(
        source_model_id="fake/patchtst",
        target_num_input_channels=1,
        source_num_input_channels=7,
        loaded_keys=1,
        skipped_keys=0,
        missing_keys=0,
        unexpected_keys=0,
        skipped=[],
        missing=[],
        unexpected=[],
    )
    return _FakePatchTST(), report


def test_patchtst_pretrained_detection_adapter_linear_probe(monkeypatch):
    import detseg.models.backbones.patchtst_pretrained as adapter
    from detseg.models.detectors.detector import build_detector

    monkeypatch.setattr(adapter, "load_patchtst_1ch_model", _fake_loader)

    model = build_detector(
        "patchtst_pretrained",
        num_classes=3,
        input_length=32,
        finetune_mode="linear_probe",
    )
    assert model.backbone.strides == (4, 8, 16)
    assert not any(p.requires_grad for p in model.backbone.encoder.parameters())

    out = model(torch.randn(2, 1, 32))
    assert out.shape[0] == 2
    assert out.shape[1] == 1 + 3 + 2


def test_patchtst_pretrained_p0_registry_full_finetune(monkeypatch):
    import detseg.models.backbones.patchtst_pretrained as adapter
    from p0.models import create_model, list_models

    monkeypatch.setattr(adapter, "load_patchtst_1ch_model", _fake_loader)

    assert "PatchTSTPretrained" in list_models(include_variants=True)
    assert "PatchTSTPretrained-Frozen" in list_models(include_variants=True)

    model = create_model("PatchTSTPretrained", input_length=32, num_classes=3)
    assert any(p.requires_grad for p in model.backbone.encoder.parameters())

    logits = model(torch.randn(2, 1, 32))
    assert logits.shape == (2, 3)
