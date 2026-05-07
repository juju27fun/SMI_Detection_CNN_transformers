"""1D YOLO-style anchor-free detection head.

A single 1x1 conv producing ``1 + nc + 2`` channels per cell:
    [0]            obj_logit
    [1 .. nc]      class logits
    [nc+1]         delta_cx_logit  (sigmoid -> [0, 1] inside the cell)
    [nc+2]         log_w           (linear, in input samples)

This is a single-scale head: it consumes only the **deepest** level of the
backbone pyramid (i.e. the coarsest-resolution feature map), reproducing
the historical behaviour before the multi-scale contract was introduced.
Multi-scale heads (FCOS-1D, RetinaNet-1D, ...) consume the full list.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class YoloHead1D(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.out_channels = 1 + num_classes + 2
        self.head = nn.Conv1d(in_channels, self.out_channels, kernel_size=1)
        # Bias init: start with low objectness so the model does not
        # predict events everywhere on epoch 1.
        nn.init.constant_(self.head.bias[0], -4.0)

    def forward(self, feats: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
        x = feats[-1] if isinstance(feats, (list, tuple)) else feats
        return self.head(x)
