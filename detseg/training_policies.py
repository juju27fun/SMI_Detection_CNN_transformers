"""Per-family optimiser policies and classification pre-training loading.

Two concerns lumped together because both live upstream of the training
loop and operate on a constructed model:

- ``family_lr_groups`` : produces parameter groups with different base
  learning rates for CNN vs transformer modules. Detection transformers
  historically want ``lr ≈ 1e-4`` with warmup; CNN detection heads are
  happy at ``lr ≈ 2e-3``. Mixing both at a single LR penalises one side
  of the comparison and kills the fairness of the benchmark.

- ``load_classif_pretrain`` : loads weights from a P0 classification
  checkpoint into a P1 detection backbone. Only the matching submodule
  names transfer (stem / conv layers / blocks / layers), the
  classification head is skipped. Reports how many tensors matched so
  the caller can sanity-check.
"""

from __future__ import annotations

import pathlib
import warnings
from typing import Iterable

import torch
import torch.nn as nn


_TRANSFORMER_MARKERS = (
    "transformer", "attention", "MultiheadAttention", "SelfAttn",
    "query_embed", "encoder_layer", "decoder_layer", "detr",
    # Pretrained adapters expose the full foundation model under this path.
    # Feed-forward and normalization layers must use the same conservative LR
    # as attention, not the detection-head/CNN LR.
    "backbone.encoder.",
)


def _is_transformer_param(name: str, module: nn.Module) -> bool:
    lname = name.lower()
    if any(m in lname for m in _TRANSFORMER_MARKERS):
        return True
    mod_name = type(module).__name__.lower()
    if any(m in mod_name for m in _TRANSFORMER_MARKERS):
        return True
    return False


def family_lr_groups(
    model: nn.Module,
    lr_cnn: float,
    lr_transformer: float,
    weight_decay: float = 1e-4,
    transformer_weight_decay: float | None = None,
) -> list[dict]:
    """Build ``param_groups`` for ``torch.optim.AdamW`` with per-family LRs.

    Heuristic: a parameter is transformer-typed if its fully-qualified
    name or its owning module type name contains one of
    ``_TRANSFORMER_MARKERS``. Everything else is treated as CNN.

    Detection transformers historically prefer a smaller weight decay;
    pass ``transformer_weight_decay`` to override. Otherwise the same
    ``weight_decay`` is applied to both groups.

    Returns
    -------
    list of dicts suitable for ``AdamW(param_groups, lr=...)`` — though
    the base ``lr`` argument is overridden per group, so any value can be
    passed to the optimiser constructor.
    """
    if transformer_weight_decay is None:
        transformer_weight_decay = weight_decay

    cnn_params: list[nn.Parameter] = []
    tr_params: list[nn.Parameter] = []
    # Build a name -> module index for efficient module-type lookup.
    module_by_name: dict[str, nn.Module] = dict(model.named_modules())
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        owner_name = pname.rsplit(".", 1)[0]
        owner = module_by_name.get(owner_name, model)
        if _is_transformer_param(pname, owner):
            tr_params.append(p)
        else:
            cnn_params.append(p)

    groups: list[dict] = []
    if cnn_params:
        groups.append({"params": cnn_params, "lr": lr_cnn, "weight_decay": weight_decay, "_family": "cnn"})
    if tr_params:
        groups.append(
            {
                "params": tr_params, "lr": lr_transformer,
                "weight_decay": transformer_weight_decay, "_family": "transformer",
            }
        )
    if not groups:
        raise RuntimeError("family_lr_groups: no trainable parameters found")
    return groups


def load_classif_pretrain(
    model: nn.Module,
    checkpoint_path: str | pathlib.Path,
    strict: bool = False,
    prefix: str = "",
) -> dict:
    """Load P0 classification weights into the detection backbone.

    Expected checkpoint format: a dict with a ``state_dict`` key (typical
    of P0's training scripts), or a raw ``state_dict``. Only keys that
    match a parameter of ``model`` (after stripping the classification
    head prefixes ``classifier``, ``fc``, ``feature_layer``) are copied.

    The P1 ResNet1DBackbone / InceptionTime1DBackbone wrap the full P0
    models (see those files). As a result the weight names line up
    almost identically — the pretrain load is mostly exact. For FCN and
    TCN (no classification backbone in P0 by default), the load is a no-op.

    Parameters
    ----------
    model : nn.Module
    checkpoint_path : str | Path
    strict : bool, default False
        If True, raise if any expected key is missing.
    prefix : str, default ""
        Prefix prepended to the checkpoint keys before matching. Useful
        when the classification model stored state_dict includes a
        wrapper module name.

    Returns
    -------
    info : dict with ``matched``, ``skipped``, ``missing`` counts.
    """
    checkpoint_path = pathlib.Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    # Skip classification-head-only parameters.
    skip_substrings = ("classifier", "fc1", "fc2", "feature_layer")

    own_names = set(dict(model.named_parameters()).keys())
    own_buffers = set(dict(model.named_buffers()).keys())
    own_keys = own_names | own_buffers

    new_state: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    matched: list[str] = []
    for key, value in state_dict.items():
        key_pref = prefix + key
        if any(s in key_pref for s in skip_substrings):
            skipped.append(key_pref)
            continue
        if key_pref in own_keys:
            # Dtype + shape must match.
            own_tensor = dict(model.named_parameters()).get(
                key_pref, dict(model.named_buffers()).get(key_pref)
            )
            if own_tensor is None:
                skipped.append(key_pref)
                continue
            if own_tensor.shape == value.shape:
                new_state[key_pref] = value
                matched.append(key_pref)
            else:
                skipped.append(
                    f"{key_pref} shape mismatch: {tuple(value.shape)} vs {tuple(own_tensor.shape)}"
                )
        else:
            # Try stripping a leading "module." from DataParallel checkpoints.
            stripped = key_pref[len("module."):] if key_pref.startswith("module.") else None
            if stripped is not None and stripped in own_keys:
                new_state[stripped] = value
                matched.append(stripped)
            else:
                skipped.append(key_pref)

    info = {
        "matched": len(matched),
        "skipped": len(skipped),
        "missing": len(own_keys) - len(matched),
        "matched_keys": matched,
        "skipped_keys": skipped[:16],  # keep only a sample for compactness
    }
    missing_expected = [k for k in own_keys if k not in matched]
    if strict and missing_expected:
        raise RuntimeError(
            f"load_classif_pretrain: {len(missing_expected)} keys not loaded under strict mode; "
            f"first few: {missing_expected[:5]}"
        )
    model.load_state_dict(new_state, strict=False)
    if len(matched) == 0:
        warnings.warn(
            f"load_classif_pretrain: no matching keys found in {checkpoint_path}. "
            "Detection model will be from-scratch.",
            stacklevel=2,
        )
    return info
