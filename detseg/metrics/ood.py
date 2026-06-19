"""Out-of-distribution (OOD) evaluation utilities for Phase 4.

Implements two model-side score extractors and a generic AUROC / FPR@95 /
AUPR computation, all aligned with the `noise_ood/*` keys in
`AGENTS.md` and `.agents/skills/detseg-metrics/SKILL.md`.

Two OOD methods are supported (both reference-grade and adapted from
`P0/train4classes.py`):

* **MSP** (Max Softmax Probability) — higher is more in-distribution.
* **Energy** (`-logsumexp(logits)` for classification, mean over time
  for dense segmentation, or negative max objectness for the YOLO
  detector) — lower is more in-distribution.

The detection variant adapts the score reduction to the head type:

* **YOLO** — output `(B, 1+nc+2, T_cells)`: MSP = max over cells of
  `sigmoid(obj) * max_softmax(class)`; energy = `-max obj_logit`.
* **FCOS** — output dict `{'cls_logits': [...], 'bbox_preds': [...],
  'centernesses': [...]}`: MSP / energy_lse are computed over all pyramid
  cells (concatenated); energy uses the centerness logit (pre-sigmoid)
  as the FCOS objectness proxy.
* **DETR** — output dict `{'class_logits': (B, Q, C+1), 'boxes': ...}`:
  scores are computed over the Q object queries; the "no object" slot
  (last column) is excluded so the four scores are symmetric with YOLO/
  FCOS.

All three heads produce the same four keys: ``msp``, ``energy``,
``energy_lse``, ``max_class_logit``.

ODIN and Mahalanobis are deferred to Phase 5 per the implementation plan
scope (`MSP + Energy` already populates the four required `noise_ood`
keys).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
)

__all__ = [
    "compute_ood_scores_detection",
    "compute_ood_scores_segmentation",
    "compute_ood_metrics",
    "evaluate_ood",
]


# ───────────────────────────────────────────────────────────────────
# Private per-head score computers
# ───────────────────────────────────────────────────────────────────

def _score_yolo(out: torch.Tensor) -> Dict[str, torch.Tensor]:
    """OOD scores for one batch from a YOLO 1D head.

    Parameters
    ----------
    out : Tensor of shape (B, 1+nc+2, T_cells)
        First channel = obj_logit, next nc channels = class logits,
        last two channels = box offsets (ignored here).

    Returns
    -------
    dict of (B,) Tensors: msp, energy, energy_lse, max_class_logit.
    """
    if out.dim() != 3 or out.shape[1] < 3:
        raise ValueError(
            f"YOLO output has unexpected shape {tuple(out.shape)}; "
            "expected (B, 1+nc+2, T_cells)."
        )
    obj_logits = out[:, 0, :]        # (B, T)
    class_logits = out[:, 1:-2, :]  # (B, nc, T)

    obj_p = torch.sigmoid(obj_logits)                                   # (B, T)
    class_softmax_max = torch.softmax(class_logits, dim=1).max(dim=1).values  # (B, T)

    # MSP = max over cells of objectness-weighted class confidence.
    msp = (obj_p * class_softmax_max).max(dim=1).values                # (B,)

    # Energy (legacy): negative max objectness logit.
    energy = -obj_logits.max(dim=1).values                             # (B,)

    # Energy (canonical Liu 2020): -max_over_cells(logsumexp(class, dim=cls)).
    energy_per_cell = -torch.logsumexp(class_logits, dim=1)            # (B, T)
    energy_lse = -((-energy_per_cell).max(dim=1).values)               # (B,)

    max_class_logit = class_logits.max(dim=1).values.max(dim=1).values  # (B,)

    return {
        "msp": msp,
        "energy": energy,
        "energy_lse": energy_lse,
        "max_class_logit": max_class_logit,
    }


def _score_fcos(out: dict) -> Dict[str, torch.Tensor]:
    """OOD scores for one batch from an FCOS 1D head.

    The head returns three lists of length ``num_levels``:
      - ``cls_logits[i]``   : (B, num_classes, T_i)  — pre-sigmoid class logits
      - ``bbox_preds[i]``   : (B, 2, T_i)            — ignored here
      - ``centernesses[i]`` : (B, 1, T_i)             — centerness logit (pre-sigmoid)

    Centerness is used as an objectness proxy, matching the YOLO "energy"
    convention: ``energy = -max_over_levels_and_cells(centerness_logit)``.

    Returns
    -------
    dict of (B,) Tensors: msp, energy, energy_lse, max_class_logit.
    """
    cls_list = out["cls_logits"]       # list of (B, C, T_i)
    ctr_list = out["centernesses"]     # list of (B, 1, T_i)

    # Concatenate all pyramid levels along the cell (time) dimension.
    # cls_all : (B, C, T_total),  ctr_all : (B, T_total)
    cls_all = torch.cat(cls_list, dim=2)                    # (B, C, T_total)
    ctr_all = torch.cat([c.squeeze(1) for c in ctr_list], dim=1)  # (B, T_total)

    # MSP: per-cell max softmax probability → reduce by max over cells.
    class_softmax_max = torch.softmax(cls_all, dim=1).max(dim=1).values  # (B, T_total)
    msp = class_softmax_max.max(dim=1).values                            # (B,)

    # Energy (legacy via centerness proxy): lower centerness logit = less ID.
    energy = -ctr_all.max(dim=1).values                                  # (B,)

    # Energy_LSE (canonical): -max_over_cells(logsumexp(cls, dim=cls)).
    energy_per_cell = -torch.logsumexp(cls_all, dim=1)                   # (B, T_total)
    energy_lse = -((-energy_per_cell).max(dim=1).values)                 # (B,)

    max_class_logit = cls_all.max(dim=1).values.max(dim=1).values        # (B,)

    return {
        "msp": msp,
        "energy": energy,
        "energy_lse": energy_lse,
        "max_class_logit": max_class_logit,
    }


def _score_detr(out: dict, num_classes: int) -> Dict[str, torch.Tensor]:
    """OOD scores for one batch from a DETR 1D head.

    The head returns:
      - ``class_logits`` : (B, Q, num_classes+1) — last slot is "no object"
      - ``boxes``        : (B, Q, 2)             — ignored here

    The "no object" slot is excluded from all scores so that the semantics
    mirror YOLO/FCOS: we measure how confident the model is that *something*
    is there, not how confident it is about the background.

    Energy (legacy proxy): ``-max_over_queries(max_class_prob_foreground)``.
    This is the closest DETR analogue to YOLO objectness — a query that has
    high foreground probability is treated as an object-like activation.

    Returns
    -------
    dict of (B,) Tensors: msp, energy, energy_lse, max_class_logit.
    """
    cls = out["class_logits"]          # (B, Q, C+1)
    # Drop the "no object" column — only foreground classes participate.
    fg_logits = cls[:, :, :num_classes]  # (B, Q, C)

    # MSP: per-query max softmax probability over foreground classes.
    fg_softmax_max = torch.softmax(fg_logits, dim=2).max(dim=2).values  # (B, Q)
    msp = fg_softmax_max.max(dim=1).values                              # (B,)

    # Energy (legacy proxy): highest foreground class confidence per signal.
    # We negate so "lower = more ID" matches the YOLO convention.
    energy = -fg_softmax_max.max(dim=1).values                         # (B,)

    # Energy_LSE (canonical): per-query -logsumexp over foreground classes.
    energy_per_query = -torch.logsumexp(fg_logits, dim=2)              # (B, Q)
    energy_lse = -((-energy_per_query).max(dim=1).values)              # (B,)

    max_class_logit = fg_logits.max(dim=2).values.max(dim=1).values    # (B,)

    return {
        "msp": msp,
        "energy": energy,
        "energy_lse": energy_lse,
        "max_class_logit": max_class_logit,
    }


# ───────────────────────────────────────────────────────────────────
# Score extractors (forward the model once over a loader)
# ───────────────────────────────────────────────────────────────────
def compute_ood_scores_detection(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Per-signal OOD scores for a 1D detector (YOLO, FCOS, or DETR).

    The head type is detected automatically from the model output:

    * ``Tensor``  → YOLO head  (`(B, 1+nc+2, T_cells)`)
    * ``dict`` with ``'cls_logits'``   → FCOS head
    * ``dict`` with ``'class_logits'`` → DETR head

    Parameters
    ----------
    model : nn.Module
        Detector whose forward returns one of the three formats above.
    loader : DataLoader
        Yields `(signals, targets)` via `yolo_collate` (targets are
        ignored — OOD scoring is unsupervised w.r.t. labels).
    device : torch.device

    Returns
    -------
    dict with float32 numpy arrays of shape `(N,)`:
        - "msp"             : per-signal max confidence over cells/queries.
          YOLO: max over cells of ``sigmoid(obj) * max_softmax(cls)``.
          FCOS: max over all pyramid cells of ``max_softmax(cls_logits)``.
          DETR: max over queries of ``max_softmax(fg_class_logits)``.
        - "energy"          : YOLO: ``-max_over_cells(obj_logit)`` (legacy).
          FCOS: ``-max_over_cells(centerness_logit)`` (pre-sigmoid proxy).
          DETR: ``-max_over_queries(fg_softmax_max)`` (objectness proxy).
          Lower = more ID in all cases. Kept for back-compat with YOLO runs.
        - "energy_lse"      : canonical Liu et al. 2020 energy score.
          ``-max_over_cells_or_queries(logsumexp(cls_logits, dim=cls))``.
          Prefer this for publication.
        - "max_class_logit" : auxiliary diagnostic, max class logit per signal.
    """
    model.train(False)
    msp_chunks: list[np.ndarray] = []
    energy_chunks: list[np.ndarray] = []
    energy_lse_chunks: list[np.ndarray] = []
    max_cls_chunks: list[np.ndarray] = []

    # We need num_classes for DETR; lazily read from the model attribute.
    num_classes: int | None = getattr(model, "num_classes", None)

    with torch.no_grad():
        for batch in loader:
            # yolo_collate returns (signals, list_of_targets)
            signals = batch[0].to(device)
            out = model(signals)

            # --- Dispatch based on output type --------------------------
            if isinstance(out, torch.Tensor):
                scores = _score_yolo(out)
            elif isinstance(out, dict) and "cls_logits" in out:
                scores = _score_fcos(out)
            elif isinstance(out, dict) and "class_logits" in out:
                if num_classes is None:
                    # Fall back: infer C from logit shape (last dim - 1).
                    num_classes = out["class_logits"].shape[-1] - 1
                scores = _score_detr(out, num_classes)
            else:
                raise ValueError(
                    "Unrecognised detector output format. "
                    "Expected a Tensor (YOLO), or a dict with key "
                    "'cls_logits' (FCOS) or 'class_logits' (DETR). "
                    f"Got: {type(out).__name__} with keys "
                    f"{list(out.keys()) if isinstance(out, dict) else 'N/A'}."
                )
            # ------------------------------------------------------------

            msp_chunks.append(scores["msp"].cpu().numpy())
            energy_chunks.append(scores["energy"].cpu().numpy())
            energy_lse_chunks.append(scores["energy_lse"].cpu().numpy())
            max_cls_chunks.append(scores["max_class_logit"].cpu().numpy())

    if not msp_chunks:
        return {
            "msp": np.zeros((0,), dtype=np.float32),
            "energy": np.zeros((0,), dtype=np.float32),
            "energy_lse": np.zeros((0,), dtype=np.float32),
            "max_class_logit": np.zeros((0,), dtype=np.float32),
        }
    return {
        "msp": np.concatenate(msp_chunks).astype(np.float32),
        "energy": np.concatenate(energy_chunks).astype(np.float32),
        "energy_lse": np.concatenate(energy_lse_chunks).astype(np.float32),
        "max_class_logit": np.concatenate(max_cls_chunks).astype(np.float32),
    }


def compute_ood_scores_segmentation(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Per-signal OOD scores for a 1D dense segmenter.

    Parameters
    ----------
    model : nn.Module
        Segmenter with eval-mode output of shape `(B, nc, L)`. MS-TCN++
        already returns the last-stage tensor in eval mode (Phase 3
        guarantee), but we defensively unwrap a list if encountered.
    loader : DataLoader
        Yields `(signal, mask)` with default collate.
    device : torch.device

    Returns
    -------
    dict with float32 numpy arrays of shape `(N,)`:
        - "msp"          : per-signal mean over time of max(softmax(logits))
        - "energy"       : per-signal mean over time of -logsumexp(logits)
        - "mean_entropy" : per-signal mean over time of prediction entropy
    """
    model.train(False)
    msp_chunks = []
    energy_chunks = []
    entropy_chunks = []

    with torch.no_grad():
        for batch in loader:
            signals = batch[0].to(device)
            logits = model(signals)
            if isinstance(logits, list):
                logits = logits[-1]
            if logits.dim() != 3:
                raise ValueError(
                    f"Segmenter logits have unexpected shape {tuple(logits.shape)}; "
                    "expected (B, nc, L)."
                )
            # Compute log-softmax once and derive probs from it: more stable
            # than `log(softmax(x).clamp_min(eps))` and cheaper (no clamp).
            log_probs = F.log_softmax(logits, dim=1)             # (B, nc, L)
            probs = log_probs.exp()                              # (B, nc, L)
            max_p = probs.max(dim=1).values                      # (B, L)
            msp = max_p.mean(dim=1)                              # (B,)

            # Energy = -logsumexp over class dim → (B, L); reduce over time.
            energy_t = -torch.logsumexp(logits, dim=1)           # (B, L)
            energy = energy_t.mean(dim=1)                        # (B,)

            # Entropy per timestep (reuses log_probs), then average over time.
            entropy_t = -(probs * log_probs).sum(dim=1)          # (B, L)
            entropy = entropy_t.mean(dim=1)                      # (B,)

            msp_chunks.append(msp.cpu().numpy())
            energy_chunks.append(energy.cpu().numpy())
            entropy_chunks.append(entropy.cpu().numpy())

    if not msp_chunks:
        return {
            "msp": np.zeros((0,), dtype=np.float32),
            "energy": np.zeros((0,), dtype=np.float32),
            "mean_entropy": np.zeros((0,), dtype=np.float32),
        }
    return {
        "msp": np.concatenate(msp_chunks).astype(np.float32),
        "energy": np.concatenate(energy_chunks).astype(np.float32),
        "mean_entropy": np.concatenate(entropy_chunks).astype(np.float32),
    }


# ───────────────────────────────────────────────────────────────────
# Generic AUROC / FPR@95 / AUPR
# ───────────────────────────────────────────────────────────────────
def _fpr_at_tpr(labels: np.ndarray, scores: np.ndarray, tpr_target: float = 0.95) -> float:
    """FPR at the smallest TPR ≥ `tpr_target`. Mirrors P0/train4classes.py."""
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = int(np.searchsorted(tpr, tpr_target))
    if idx >= len(fpr):
        return float(fpr[-1])
    return float(fpr[idx])


def compute_ood_metrics(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    higher_is_id: bool = True,
) -> Dict[str, float]:
    """AUROC + FPR@95 + AUPR for a single (id, ood) score pair.

    Parameters
    ----------
    id_scores : (N_id,) array
    ood_scores : (N_ood,) array
    higher_is_id : bool, default True
        If True, higher score = more in-distribution. If False, the
        function negates the scores internally so that the returned
        AUROC always treats "high score → ID" as positive.

    Returns
    -------
    dict with keys:
        auroc, fpr95, aupr, avg_id, avg_ood
    """
    id_arr = np.asarray(id_scores, dtype=np.float64).ravel()
    ood_arr = np.asarray(ood_scores, dtype=np.float64).ravel()
    n_id = id_arr.shape[0]
    n_ood = ood_arr.shape[0]
    if n_id == 0 or n_ood == 0:
        return {
            "auroc": float("nan"),
            "fpr95": float("nan"),
            "aupr": float("nan"),
            "avg_id": float(id_arr.mean()) if n_id else float("nan"),
            "avg_ood": float(ood_arr.mean()) if n_ood else float("nan"),
        }

    # Always orient so higher = more ID.
    sign = 1.0 if higher_is_id else -1.0
    scores = np.concatenate([sign * id_arr, sign * ood_arr])
    labels = np.concatenate([np.ones(n_id), np.zeros(n_ood)])

    auroc = float(roc_auc_score(labels, scores))
    fpr95 = _fpr_at_tpr(labels, scores, tpr_target=0.95)
    aupr = float(average_precision_score(labels, scores))

    return {
        "auroc": auroc,
        "fpr95": fpr95,
        "aupr": aupr,
        "avg_id": float(id_arr.mean()),
        "avg_ood": float(ood_arr.mean()),
    }


def evaluate_ood(
    id_score_dict: Dict[str, np.ndarray],
    ood_score_dict: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Compute AUROC/FPR@95/AUPR for both MSP and Energy at once.

    Polarity:
        - MSP    : higher = more ID  (`higher_is_id=True`)
        - Energy : lower  = more ID  (`higher_is_id=False`)

    Both dicts must contain the keys `"msp"` and `"energy"`.

    Returns
    -------
    {
        "msp":    {"auroc":…, "fpr95":…, "aupr":…, "avg_id":…, "avg_ood":…},
        "energy": {"auroc":…, "fpr95":…, "aupr":…, "avg_id":…, "avg_ood":…},
    }
    """
    for key in ("msp", "energy"):
        if key not in id_score_dict:
            raise KeyError(f"id_score_dict missing required key {key!r}")
        if key not in ood_score_dict:
            raise KeyError(f"ood_score_dict missing required key {key!r}")
    return {
        "msp": compute_ood_metrics(
            id_score_dict["msp"], ood_score_dict["msp"], higher_is_id=True,
        ),
        "energy": compute_ood_metrics(
            id_score_dict["energy"], ood_score_dict["energy"], higher_is_id=False,
        ),
    }
