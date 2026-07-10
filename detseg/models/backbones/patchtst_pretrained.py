"""Public-pretrained PatchTST adapter for P1 detection.

This keeps the historical ``patchtst`` backbone as the local from-scratch
implementation and exposes the Hugging Face pretrained checkpoint under the
separate ``patchtst_pretrained`` name.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from detseg.models.backbones.base import Backbone1D
from detseg.models.backbones.patchtst1d import _StrideReducer1D


_P3_ROOT = Path(__file__).resolve().parents[4] / "P3_SSL"
if str(_P3_ROOT) not in sys.path:
    sys.path.insert(0, str(_P3_ROOT))

from p3_ssl.pretrained_backbones import (  # noqa: E402
    DEFAULT_HF_CACHE,
    PATCHTST_DEFAULT_ID,
    load_patchtst_1ch_model,
)


def _patchtst_tokens(outputs: Any) -> torch.Tensor:
    hidden = outputs.last_hidden_state
    if hidden.ndim == 4:
        if hidden.size(1) != 1:
            hidden = hidden.mean(dim=1)
        else:
            hidden = hidden.squeeze(1)
    if hidden.ndim != 3:
        raise RuntimeError(f"Unexpected PatchTST hidden shape: {tuple(hidden.shape)}")
    return hidden.transpose(1, 2).contiguous()


class PatchTSTPretrained1DBackbone(Backbone1D):
    """PatchTST HF checkpoint adapted to the P1 feature-pyramid contract.

    Parameters
    ----------
    finetune_mode : {"linear_probe", "full"}, default "linear_probe"
        ``linear_probe`` freezes the HF encoder and trains only the detection
        projections/reducers/head. ``full`` leaves the encoder trainable.
    """

    def __init__(
        self,
        in_channels: int = 1,
        input_length: int | None = None,
        model_id: str = PATCHTST_DEFAULT_ID,
        cache_dir: str | Path | None = DEFAULT_HF_CACHE,
        finetune_mode: str = "linear_probe",
        proj_channels: int = 256,
    ) -> None:
        if in_channels != 1:
            raise ValueError("PatchTSTPretrained1DBackbone supports only 1-channel OFI input")
        if finetune_mode not in {"linear_probe", "full"}:
            raise ValueError("finetune_mode must be 'linear_probe' or 'full'")

        self.model_id = model_id
        self.finetune_mode = finetune_mode
        self.context_length = int(input_length) if input_length is not None else None
        encoder, report = load_patchtst_1ch_model(
            model_id=model_id,
            cache_dir=Path(cache_dir) if cache_dir is not None else None,
            device="cpu",
            context_length=self.context_length,
        )
        config = encoder.config
        hidden_size = int(getattr(config, "d_model", getattr(config, "hidden_size", 128)))
        patch_stride = int(getattr(config, "patch_stride", getattr(config, "stride", 12)))
        if patch_stride <= 0:
            raise ValueError(f"Invalid PatchTST patch stride: {patch_stride}")

        super().__init__(
            feature_channels=(hidden_size, hidden_size, hidden_size),
            strides=(patch_stride, patch_stride * 2, patch_stride * 4),
            proj_channels=proj_channels,
        )
        self.encoder = encoder
        self.pretrained_transfer_report = (
            asdict(report) if is_dataclass(report) else dict(vars(report))
        )
        self.pretrained_metadata = {
            **self.pretrained_transfer_report,
            "model_key": "patchtst_pretrained",
            "finetune_mode": finetune_mode,
            "patch_length": int(getattr(config, "patch_length", patch_stride)),
            "patch_stride": patch_stride,
            "context_length": int(getattr(config, "context_length", self.context_length or 0)),
            "input_representation": "1-channel OFI tensor, same normalized signal as P1 detector input",
        }
        self.reducer_2 = _StrideReducer1D(hidden_size)
        self.reducer_4 = _StrideReducer1D(hidden_size)

        if finetune_mode == "linear_probe":
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        signals = x.squeeze(1)
        past_values = signals.unsqueeze(-1)
        if self.finetune_mode == "linear_probe":
            with torch.no_grad():
                outputs = self.encoder(past_values=past_values)
            c1 = _patchtst_tokens(outputs).detach()
        else:
            outputs = self.encoder(past_values=past_values)
            c1 = _patchtst_tokens(outputs)

        c2 = self.reducer_2(c1)
        c3 = self.reducer_4(c2)
        return [c1, c2, c3]
