"""DETR-1D: detection transformer for 1D interval prediction.

Minimum-viable adaptation of Carion et al., "End-to-End Object Detection with
Transformers" (ECCV 2020) to 1D. The encoder consumes the deepest level of
the ``Backbone1D`` pyramid (shape ``(B, C, L/stride)``); the decoder runs
``num_queries`` learned object queries that cross-attend to the encoder
memory and produce, per query:

- a classification logit vector of size ``num_classes + 1`` (the extra slot
  is the "no object" label),
- a normalised ``(cx, w)`` pair in ``[0, 1]`` via sigmoid.

No anchors, no NMS: the set-prediction loss (``DETR1DLoss``) uses a
Hungarian matcher to assign each GT to at most one query. Predictions with
argmax class == "no object" are discarded at decode time.

This is a vanilla DETR — dense multi-head self-attention over the encoder
tokens. At stride 32 and ``input_length=16384`` the encoder sequence has
only 512 tokens, which is tractable. A follow-up (Deformable DETR-1D) can
swap the attention for linear-time deformable attention and include more
levels of the backbone pyramid.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from detseg.models.backbones import Backbone1D


def _sinusoidal_pe(length: int, d_model: int, device: torch.device) -> torch.Tensor:
    """Standard sinusoidal 1D positional encoding ``(L, d_model)``."""
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(length, d_model, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class DETR1D(nn.Module):
    """DETR-1D detector.

    Parameters
    ----------
    backbone : Backbone1D
        Multi-scale backbone (only the deepest level is used here).
    num_classes : int
    num_queries : int, default 30
        Number of learned object queries. Upper bound on predictions per
        sample. Should exceed the max expected event count.
    d_model : int, default 256
        Width of encoder/decoder attention. Must match backbone proj channels.
    nhead : int, default 8
    num_encoder_layers : int, default 3
    num_decoder_layers : int, default 3
    dim_feedforward : int, default 1024
    dropout : float, default 0.1
    """

    def __init__(
        self,
        backbone: Backbone1D,
        num_classes: int,
        num_queries: int = 30,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.d_model = d_model

        backbone_ch = backbone.out_channels_per_level[-1]
        if backbone_ch != d_model:
            self.input_proj: nn.Module = nn.Conv1d(backbone_ch, d_model, kernel_size=1)
        else:
            self.input_proj = nn.Identity()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.query_embed = nn.Embedding(num_queries, d_model)

        # Prediction heads.
        self.class_head = nn.Linear(d_model, num_classes + 1)  # +1 for "no object"
        self.box_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 2),  # (cx, w) raw, sigmoid at output
        )

        # Init: classification bias low so "no object" dominates at init.
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        with torch.no_grad():
            self.class_head.bias.fill_(0.0)
            self.class_head.bias[-1] = -bias_value  # push "no object" up

    def forward(self, x: torch.Tensor) -> dict:
        feats = self.backbone(x)[-1]  # (B, C, L)
        feats = self.input_proj(feats)  # (B, d_model, L)
        B, D, L = feats.shape

        # To (L, B, D) for nn.Transformer.
        memory_in = feats.permute(2, 0, 1)
        pe = _sinusoidal_pe(L, D, feats.device).unsqueeze(1)  # (L, 1, D)
        memory_in = memory_in + pe

        memory = self.encoder(memory_in)  # (L, B, D)

        queries = self.query_embed.weight  # (Q, D)
        query_in = queries.unsqueeze(1).expand(-1, B, -1)  # (Q, B, D)
        tgt = torch.zeros_like(query_in)
        hs = self.decoder(tgt=tgt + query_in, memory=memory)  # (Q, B, D)

        hs = hs.permute(1, 0, 2)  # (B, Q, D)
        class_logits = self.class_head(hs)  # (B, Q, K+1)
        boxes = torch.sigmoid(self.box_head(hs))  # (B, Q, 2) in [0, 1]
        return {"class_logits": class_logits, "boxes": boxes}
