"""Official MOMENT adapter for P1 detection.

The P3/MOMENT probe code uses mean-pooled sequence embeddings. Detection needs
dense temporal tokens, so this adapter mirrors the official ``embed`` path up
to the transformer output and exposes the unpooled patch tokens as a
``Backbone1D`` feature pyramid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from detseg.models.backbones.base import Backbone1D
from detseg.models.backbones.patchtst1d import _StrideReducer1D


from p3_ssl.pretrained_backbones import (
    DEFAULT_HF_CACHE,
    MOMENT_DEFAULT_ID,
    load_moment_official_model,
)


def _get_config_value(configs: Any, name: str, default: Any = None) -> Any:
    if hasattr(configs, "getattr"):
        return configs.getattr(name, default)
    return getattr(configs, name, default)


def _last_hidden_state(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, "last_hidden_state"):
        return outputs.last_hidden_state
    if isinstance(outputs, (tuple, list)) and outputs:
        return outputs[0]
    raise RuntimeError(f"Unexpected MOMENT encoder output type: {type(outputs)!r}")


def _seq_mask_to_patch_view(mask: torch.Tensor, patch_len: int) -> torch.Tensor:
    return mask.unfold(dimension=-1, size=patch_len, step=patch_len).amin(dim=-1)


def moment_dense_tokens(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return dense MOMENT tokens as ``(B, d_model, n_patches)``.

    This is the official ``MOMENT.embed`` computation with the final mean
    reduction removed. It intentionally lives outside the class so tests can
    validate the extraction logic without instantiating the full adapter.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected x with shape (B, C, L), got {tuple(x.shape)}")

    batch_size, n_channels, seq_len = x.shape
    patch_len = int(getattr(model, "patch_len", _get_config_value(model.configs, "patch_len")))
    d_model = int(_get_config_value(model.configs, "d_model"))
    input_mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=x.device)

    x_enc = model.normalizer(x=x, mask=input_mask, mode="norm")
    x_enc = torch.nan_to_num(x_enc, nan=0, posinf=0, neginf=0)
    x_enc = model.tokenizer(x=x_enc)
    enc_in = model.patch_embedding(x_enc, mask=input_mask)

    n_patches = enc_in.shape[2]
    enc_in = enc_in.reshape(batch_size * n_channels, n_patches, d_model)
    attention_mask = _seq_mask_to_patch_view(input_mask, patch_len).repeat_interleave(
        n_channels, dim=0
    )
    outputs = model.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)
    enc_out = _last_hidden_state(outputs)
    enc_out = enc_out.reshape(batch_size, n_channels, n_patches, d_model)

    # P1 currently uses univariate detector inputs. Keep the channel mean so the
    # extractor remains well-defined if a future caller supplies C>1.
    tokens = enc_out.mean(dim=1)
    return tokens.transpose(1, 2).contiguous()


class MomentOfficialBackbone1D(Backbone1D):
    """Official MOMENT checkpoint adapted to the P1 detection contract.

    ``linear_probe`` freezes the MOMENT encoder/tokenizer stack and trains only
    P1 detection projections/reducers/heads. ``full`` fine-tunes MOMENT.
    """

    def __init__(
        self,
        in_channels: int = 1,
        input_length: int | None = None,
        model_id: str = MOMENT_DEFAULT_ID,
        cache_dir: str | Path | None = DEFAULT_HF_CACHE,
        finetune_mode: str = "linear_probe",
        proj_channels: int = 256,
    ) -> None:
        if in_channels != 1:
            raise ValueError("MomentOfficialBackbone1D supports only 1-channel OFI input")
        if finetune_mode not in {"linear_probe", "full"}:
            raise ValueError("finetune_mode must be 'linear_probe' or 'full'")

        seq_len = int(input_length) if input_length is not None else 4096
        moment = load_moment_official_model(
            model_id=model_id,
            cache_dir=Path(cache_dir) if cache_dir is not None else None,
            device="cpu",
            seq_len=seq_len,
        )
        configs = moment.configs
        hidden_size = int(_get_config_value(configs, "d_model"))
        patch_stride = int(_get_config_value(configs, "patch_stride_len", 8))
        patch_len = int(_get_config_value(configs, "patch_len", patch_stride))
        if patch_stride <= 0:
            raise ValueError(f"Invalid MOMENT patch stride: {patch_stride}")

        super().__init__(
            feature_channels=(hidden_size, hidden_size, hidden_size),
            strides=(patch_stride, patch_stride * 2, patch_stride * 4),
            proj_channels=proj_channels,
        )
        self.encoder = moment
        self.finetune_mode = finetune_mode
        self.reducer_2 = _StrideReducer1D(hidden_size)
        self.reducer_4 = _StrideReducer1D(hidden_size)
        self.pretrained_metadata = {
            "model_key": "moment_official",
            "model_id": model_id,
            "cache_dir": None if cache_dir is None else str(cache_dir),
            "finetune_mode": finetune_mode,
            "seq_len": seq_len,
            "patch_length": patch_len,
            "patch_stride": patch_stride,
            "input_representation": "1-channel OFI tensor, same normalized signal as P1 detector input",
            "dense_token_extractor": "mirrors official MOMENT.embed before mean pooling",
        }

        if finetune_mode == "linear_probe":
            for param in self.encoder.parameters():
                param.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True) -> "MomentOfficialBackbone1D":
        super().train(mode)
        if self.finetune_mode == "linear_probe":
            self.encoder.eval()
        return self

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.finetune_mode == "linear_probe":
            with torch.no_grad():
                c1 = moment_dense_tokens(self.encoder, x).detach()
        else:
            c1 = moment_dense_tokens(self.encoder, x)

        c2 = self.reducer_2(c1)
        c3 = self.reducer_4(c2)
        return [c1, c2, c3]
