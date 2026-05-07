"""Swin-1D backbone: hierarchical transformer with shifted windowed attention.

1D adaptation of Liu et al., "Swin Transformer: Hierarchical Vision
Transformer using Shifted Windows" (ICCV 2021). Key properties:

- **Linear-time attention** thanks to local window partitioning: each
  attention head only attends inside a fixed-size window (default
  ``window_size=16`` timesteps).
- **Hierarchical pyramid** built from patch merging: every stage halves
  the token length and doubles the channel width, giving the three
  pyramid levels we need.
- **Shifted windows** every other block so tokens at the edge of one
  window can exchange information with the next window on the next
  layer -- this is what makes Swin competitive with full attention.

Enrichment additions (faithful to Liu et al. 2021 + CaiT Touvron 2021):
  - **DropPath / Stochastic Depth** (Huang et al. 2016): per-sample
    Bernoulli mask, linearly increasing schedule from 0 to
    ``drop_path_rate`` across all blocks in depth-first order.
  - **LayerScale** (Touvron et al. CaiT 2021): learnable per-channel
    scalars ``gamma1`` / ``gamma2`` initialised at 1e-6, multiplied onto
    each residual branch before DropPath.
  - **Relative Position Bias 1D** (Liu 2021 Eq. 4): additive bias table
    of shape ``(2*W-1, num_heads)`` indexed by token-pair relative
    positions, injected into attention scores before softmax.

Configuration mapped to our 1D benchmark:
  - Patch embed with stride 4 (so the first attended token represents 4
    samples) -> first stage operates on ``L/4`` tokens.
  - Three hierarchical stages with strides ``(4, 8, 16)`` -- combined
    with one additional patch merge the final stride lands at 32.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from detseg.models.backbones.base import Backbone1D


# ---------------------------------------------------------------------------
# DropPath (Stochastic Depth -- Huang et al. 2016)
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    """Per-sample stochastic depth regularisation.

    During training, each sample in the batch is independently dropped with
    probability ``drop_prob`` (the entire residual branch is zeroed and the
    surviving samples are rescaled so the expected value is preserved).
    During evaluation the module is an identity.

    The mask shape ``(B, 1, 1)`` broadcasts over ``(B, L, C)`` token
    tensors, matching the row-wise drop semantics of the official Swin
    implementation (drop per sample, not per token).
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        # Bernoulli mask: shape (B, 1, 1) to broadcast over (B, L, C).
        mask = torch.empty(x.shape[0], 1, 1, dtype=x.dtype, device=x.device)
        mask.bernoulli_(keep_prob)
        mask.div_(keep_prob)  # scale so E[output] == input
        return x * mask


# ---------------------------------------------------------------------------
# Utility functions for window partitioning and cyclic-shift masking
# ---------------------------------------------------------------------------

def _window_partition(x: torch.Tensor, window: int) -> torch.Tensor:
    """``(B, L, C) -> (B * L/W, W, C)``."""
    B, L, C = x.shape
    pad = (window - L % window) % window
    if pad > 0:
        x = F.pad(x, (0, 0, 0, pad))
        L = L + pad
    x = x.reshape(B, L // window, window, C)
    x = x.reshape(B * (L // window), window, C)
    return x


def _window_reverse(x: torch.Tensor, window: int, L_target: int) -> torch.Tensor:
    """``(B * L/W, W, C) -> (B, L, C)`` (trims padding)."""
    _, W, C = x.shape
    assert W == window
    L_padded = (L_target + window - 1) // window * window
    n_win = L_padded // window
    B = x.shape[0] // n_win
    x = x.reshape(B, L_padded, C)
    return x[:, :L_target, :]


def _shift_attn_mask(L: int, window: int, shift: int, device: torch.device) -> torch.Tensor:
    """Build the Swin cyclic-shift attention mask (1D).

    After ``torch.roll(x, shifts=-shift, dims=1)`` the last ``shift``
    tokens of the rolled sequence come from the *start* of the original
    sequence (wrap-around), while the preceding tokens remain in their
    original neighbourhood. Inside a window that straddles this seam,
    tokens from the two regions should not attend to each other -- they
    are not adjacent in the original signal.

    Returns a float mask of shape ``(n_windows, window, window)`` with
    ``0.0`` where attention is allowed and ``-inf`` where it must be
    blocked. Windows that don't cross the seam get an all-zeros mask.
    """
    L_padded = (L + window - 1) // window * window
    seg = torch.zeros(L_padded, dtype=torch.long, device=device)
    # Rolled positions in [L - shift, L) came from the original sequence's
    # beginning -- mark them as segment 1; everything else is segment 0.
    seg[L - shift: L] = 1
    # Padding tokens (if any, in [L, L_padded)) belong to their natural
    # last-window region -- give them segment 0 as well; the window mask
    # beyond the true sequence length is harmless since those tokens are
    # 0-valued anyway.
    n_win = L_padded // window
    seg_win = seg.view(n_win, window)  # (n_win, W)
    # Pairwise equality: True where q and k share a segment.
    allowed = seg_win.unsqueeze(1) == seg_win.unsqueeze(2)  # (n_win, W, W)
    mask = torch.zeros((n_win, window, window), dtype=torch.float32, device=device)
    mask.masked_fill_(~allowed, float("-inf"))
    return mask


# ---------------------------------------------------------------------------
# Window Self-Attention with Relative Position Bias (Liu et al. 2021 Eq. 4)
# ---------------------------------------------------------------------------

class _WindowAttention1D(nn.Module):
    """Local window self-attention with 1D relative position bias.

    Replaces ``nn.MultiheadAttention`` so that the relative position bias
    table can be added directly to the raw attention logits before softmax --
    something the built-in module does not expose.

    Parameters
    ----------
    dim : int
        Total embedding dimension (must be divisible by ``num_heads``).
    num_heads : int
    window_size : int
        Number of tokens inside each window (W).
    dropout : float, default 0.0
        Applied both to attention weights and to the output projection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, (
            f"dim={dim} must be divisible by num_heads={num_heads}"
        )
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

        # Relative position bias table: (2W-1, num_heads).
        # One scalar per relative offset in [-W+1, W-1] per head.
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(2 * window_size - 1, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Pre-compute relative position index (W, W) with values in [0, 2W-2].
        # rel[i, j] = j - i + (W - 1)
        coords = torch.arange(window_size)                            # (W,)
        rel = coords[None, :] - coords[:, None] + (window_size - 1)  # (W, W)
        self.register_buffer("relative_position_index", rel.long())

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor, shape ``(B*n_win, W, C)``
        attn_mask : Tensor or None
            Additive float mask of shape ``(B*n_win, num_heads, W, W)`` or
            ``(B*n_win, 1, W, W)``.  Values 0.0 (allow) or -inf (block).

        Returns
        -------
        Tensor, shape ``(B*n_win, W, C)``
        """
        BW, W, C = x.shape
        H = self.num_heads
        D = self.head_dim

        # QKV projection: (BW, W, 3*C) -> (3, BW, H, W, D)
        qkv = self.qkv(x).reshape(BW, W, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (BW, H, W, D)

        # Scaled dot-product scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (BW, H, W, W)

        # Add relative position bias: table (2W-1, H), index (W, W)
        rpb = self.relative_position_bias_table[
            self.relative_position_index.view(-1)   # (W*W,)
        ].view(W, W, H).permute(2, 0, 1)            # (H, W, W)
        attn = attn + rpb.unsqueeze(0)              # broadcast over BW dim

        # Optional cyclic-shift mask (additive; -inf blocks cross-region pairs)
        if attn_mask is not None:
            attn = attn + attn_mask

        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        # Aggregate values and project back to C
        out = (attn @ v).transpose(1, 2).reshape(BW, W, C)  # (BW, W, C)
        out = self.proj(out)
        out = self.proj_dropout(out)
        return out


# ---------------------------------------------------------------------------
# Swin Block (W-MSA / SW-MSA + MLP) with LayerScale and DropPath
# ---------------------------------------------------------------------------

class _SwinBlock(nn.Module):
    """One Swin block: (shifted) window self-attention + MLP.

    Enriched relative to the bare Swin block with:
    - **LayerScale** (CaiT 2021): per-channel learnable scalars
      ``gamma1`` / ``gamma2`` init 1e-6, multiplied onto each residual
      branch *before* DropPath.
    - **DropPath** (stochastic depth, Huang 2016): per-sample drop at
      rate ``drop_path_rate``; both branches share the same module.
    - **_WindowAttention1D**: custom attention replacing
      ``nn.MultiheadAttention`` to support relative position bias.

    Canonical residual order (CaiT Eq. 1):
        x = x + drop_path(gamma1 * attn(norm1(x)))
        x = x + drop_path(gamma2 * mlp(norm2(x)))
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        shift: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.window = window_size
        self.shift = shift
        self.num_heads = num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowAttention1D(dim, num_heads, window_size, dropout=dropout)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

        # LayerScale: init 1e-6 (near-zero at start, grows via gradient).
        self.gamma1 = nn.Parameter(torch.ones(dim) * 1e-6)
        self.gamma2 = nn.Parameter(torch.ones(dim) * 1e-6)

        # DropPath: shared instance for both branches per forward call.
        self.drop_path = (
            DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        B, L, C = x.shape
        residual = x
        x = self.norm1(x)

        if self.shift > 0:
            x = torch.roll(x, shifts=-self.shift, dims=1)
            # Build the cyclic-shift mask.  L_padded >= L (rounded up to
            # nearest multiple of window_size).
            L_padded = (L + self.window - 1) // self.window * self.window
            n_win = L_padded // self.window
            win_mask = _shift_attn_mask(L, self.window, self.shift, x.device)
            # _WindowAttention1D expects (B*n_win, num_heads, W, W) or
            # (B*n_win, 1, W, W).  We use the latter: broadcast over heads
            # inside _WindowAttention1D via standard broadcasting rules.
            attn_mask = (
                win_mask                                            # (n_win, W, W)
                .unsqueeze(0)                                       # (1, n_win, W, W)
                .expand(B, -1, -1, -1)                             # (B, n_win, W, W)
                .reshape(B * n_win, 1, self.window, self.window)   # (B*n_win, 1, W, W)
            )
        else:
            attn_mask = None

        windows = _window_partition(x, self.window)             # (B*n_win, W, C)
        attn_out = self.attn(windows, attn_mask=attn_mask)      # (B*n_win, W, C)
        x = _window_reverse(attn_out, self.window, L)           # (B, L, C)

        if self.shift > 0:
            x = torch.roll(x, shifts=self.shift, dims=1)

        # Branch 1: LayerScale then DropPath, then residual add.
        x = residual + self.drop_path(self.gamma1 * x)

        # Branch 2: MLP with LayerScale then DropPath, then residual add.
        x = x + self.drop_path(self.gamma2 * self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Patch Merge (halve length, double channels)
# ---------------------------------------------------------------------------

class _PatchMerge(nn.Module):
    """Halve the token length and double the channel width."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.reduction = nn.Linear(2 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(2 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) with L assumed even (pad if not).
        B, L, C = x.shape
        if L % 2 != 0:
            x = F.pad(x, (0, 0, 0, 1))
            L += 1
        x = x.reshape(B, L // 2, 2 * C)
        x = self.reduction(x)
        return self.norm(x)


# ---------------------------------------------------------------------------
# Swin-1D Backbone
# ---------------------------------------------------------------------------

class Swin1DBackbone(Backbone1D):
    """Swin-1D hierarchical transformer backbone.

    Parameters
    ----------
    in_channels : int, default 1
    patch_size : int, default 4
        Stride of the initial patch embedding (samples per first token).
    embed_dim : int, default 64
        Channels after patch embedding; doubled at each patch merge.
    depths : tuple of int, default (2, 2, 2)
        Number of Swin blocks per stage.
    num_heads : tuple of int, default (2, 4, 8)
    window_size : int, default 16
    proj_channels : int, default 256
    drop_path_rate : float, default 0.1
        Maximum stochastic-depth drop probability.  A linearly increasing
        schedule from 0 to ``drop_path_rate`` is distributed across all
        blocks in depth-first order (stage1 -> stage2 -> stage3).
        Set to 0.0 to disable DropPath (reproduces pre-enrichment behaviour
        with gamma1/gamma2 still present but equivalent to a fixed scale).
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 4,
        embed_dim: int = 64,
        depths: tuple = (2, 2, 2),
        num_heads: tuple = (2, 4, 8),
        window_size: int = 16,
        proj_channels: int = 256,
        drop_path_rate: float = 0.1,
    ) -> None:
        if len(depths) != 3 or len(num_heads) != 3:
            raise ValueError("Swin-1D uses exactly 3 stages (depths / num_heads length 3)")

        # After patch embed (stride=patch_size), we apply 3 stages, each
        # followed by a PatchMerge that halves the length and doubles the
        # channel count. So the three pyramid outputs are:
        #   c1: after merge1 -- stride patch*2, dim 2*embed_dim
        #   c2: after merge2 -- stride patch*4, dim 4*embed_dim
        #   c3: after merge3 -- stride patch*8, dim 8*embed_dim
        raw_channels = (
            embed_dim * 2,
            embed_dim * 4,
            embed_dim * 8,
        )
        strides = (
            patch_size * 2,  # 8 with default patch_size=4
            patch_size * 4,  # 16
            patch_size * 8,  # 32
        )

        super().__init__(
            feature_channels=raw_channels,
            strides=strides,
            proj_channels=proj_channels,
        )

        self.patch_embed = nn.Conv1d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.patch_norm = nn.LayerNorm(embed_dim)

        # Linear DropPath schedule across all blocks (depth-first order).
        total_blocks = sum(depths)
        if total_blocks <= 1:
            dpr = [0.0] * max(total_blocks, 1)
        else:
            dpr = [
                drop_path_rate * i / (total_blocks - 1)
                for i in range(total_blocks)
            ]

        # Build stages, distributing dpr values in block order.
        block_idx = 0

        self.stage1 = nn.ModuleList(
            [
                _SwinBlock(
                    embed_dim, num_heads[0], window_size,
                    shift=0 if i % 2 == 0 else window_size // 2,
                    drop_path_rate=dpr[block_idx + i],
                )
                for i in range(depths[0])
            ]
        )
        block_idx += depths[0]
        self.merge1 = _PatchMerge(embed_dim)

        self.stage2 = nn.ModuleList(
            [
                _SwinBlock(
                    embed_dim * 2, num_heads[1], window_size,
                    shift=0 if i % 2 == 0 else window_size // 2,
                    drop_path_rate=dpr[block_idx + i],
                )
                for i in range(depths[1])
            ]
        )
        block_idx += depths[1]
        self.merge2 = _PatchMerge(embed_dim * 2)

        self.stage3 = nn.ModuleList(
            [
                _SwinBlock(
                    embed_dim * 4, num_heads[2], window_size,
                    shift=0 if i % 2 == 0 else window_size // 2,
                    drop_path_rate=dpr[block_idx + i],
                )
                for i in range(depths[2])
            ]
        )
        self.merge3 = _PatchMerge(embed_dim * 4)

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        # x: (B, 1, L) -> patch embed -> (B, embed_dim, L/patch)
        h = self.patch_embed(x)  # (B, C, L')
        h = h.transpose(1, 2)   # (B, L', C)
        h = self.patch_norm(h)

        # Stage 1 -- after one patch merge (2x downsampling) we land on stride
        # patch_size * 2 which matches the declared first pyramid level.
        for blk in self.stage1:
            h = blk(h)
        c1 = self.merge1(h)  # (B, L/8, 2*embed_dim)

        h1 = c1
        for blk in self.stage2:
            h1 = blk(h1)
        c2 = self.merge2(h1)  # (B, L/16, 4*embed_dim)

        h2 = c2
        for blk in self.stage3:
            h2 = blk(h2)
        c3 = self.merge3(h2)  # (B, L/32, 8*embed_dim)

        # Back to (B, C, L) for head / projection compatibility.
        return [
            c1.transpose(1, 2),
            c2.transpose(1, 2),
            c3.transpose(1, 2),
        ]


if __name__ == "__main__":
    b = Swin1DBackbone()
    x = torch.randn(2, 1, 16384)
    outs = b(x)
    print(f"Swin-1D pyramid: {[tuple(o.shape) for o in outs]}")
    print(f"strides={b.strides}  out_channels={b.out_channels_per_level}")
    print(f"params: {sum(p.numel() for p in b.parameters()):,}")
