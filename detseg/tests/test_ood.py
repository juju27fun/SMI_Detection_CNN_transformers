"""Pure-numpy sanity tests for the OOD metric primitives.

Five fast assertions, all CPU, no torch / no dataset / no models. Runs
in well under 5 seconds. Invoke via `python -m detseg.tests.test_ood`.
"""

from __future__ import annotations

import numpy as np

from detseg.metrics import compute_ood_metrics, evaluate_ood


def test_random_scores_auroc_near_half():
    """Drawing from the same distribution → AUROC indistinguishable from 0.5."""
    rng = np.random.default_rng(0)
    id_scores = rng.normal(0.0, 1.0, size=1000)
    ood_scores = rng.normal(0.0, 1.0, size=1000)
    m = compute_ood_metrics(id_scores, ood_scores, higher_is_id=True)
    assert 0.45 <= m["auroc"] <= 0.55, f"random AUROC = {m['auroc']:.4f}"
    print(f"OK random:    auroc={m['auroc']:.4f}  fpr95={m['fpr95']:.4f}")


def test_perfectly_separated_msp_polarity():
    """Disjoint score ranges → AUROC = 1.0 and FPR@95 ≈ 0."""
    rng = np.random.default_rng(1)
    id_scores = rng.uniform(1.0, 2.0, size=500)   # high
    ood_scores = rng.uniform(-2.0, -1.0, size=500)  # low
    m = compute_ood_metrics(id_scores, ood_scores, higher_is_id=True)
    assert m["auroc"] == 1.0, f"perfect AUROC = {m['auroc']:.6f}"
    assert m["fpr95"] < 1e-6, f"perfect FPR@95 = {m['fpr95']:.6f}"
    assert abs(m["aupr"] - 1.0) < 1e-9, f"perfect AUPR = {m['aupr']:.6f}"
    print(f"OK perfect msp:    auroc={m['auroc']:.4f}  fpr95={m['fpr95']:.4g}")


def test_polarity_flip_energy_style():
    """Same data, energy-style polarity → AUROC must still be 1.0 after flip."""
    rng = np.random.default_rng(2)
    # Mimic energy: lower = more ID. ID is low, OOD is high.
    id_scores = rng.uniform(-2.0, -1.0, size=500)
    ood_scores = rng.uniform(1.0, 2.0, size=500)
    m = compute_ood_metrics(id_scores, ood_scores, higher_is_id=False)
    assert m["auroc"] == 1.0, f"flipped AUROC = {m['auroc']:.6f}"
    assert m["fpr95"] < 1e-6, f"flipped FPR@95 = {m['fpr95']:.6f}"
    print(f"OK polarity flip:  auroc={m['auroc']:.4f}  fpr95={m['fpr95']:.4g}")


def test_determinism():
    """Two calls with the same arrays must return identical dicts."""
    rng = np.random.default_rng(3)
    id_scores = rng.normal(1.0, 0.5, size=300)
    ood_scores = rng.normal(0.0, 0.5, size=300)
    m1 = compute_ood_metrics(id_scores, ood_scores, higher_is_id=True)
    m2 = compute_ood_metrics(id_scores, ood_scores, higher_is_id=True)
    assert m1.keys() == m2.keys()
    for k in m1:
        assert m1[k] == m2[k], f"non-deterministic: {k} {m1[k]} vs {m2[k]}"
    print(f"OK determinism:    auroc={m1['auroc']:.4f}")


def test_evaluate_ood_glue():
    """`evaluate_ood` returns both methods with all sub-fields and correct
    polarity handling (energy is intrinsically lower-is-ID)."""
    rng = np.random.default_rng(4)
    # MSP: ID high, OOD low
    msp_id = rng.uniform(0.7, 1.0, size=200)
    msp_ood = rng.uniform(0.0, 0.3, size=200)
    # Energy: ID low, OOD high
    energy_id = rng.uniform(-5.0, -3.0, size=200)
    energy_ood = rng.uniform(-1.0, 1.0, size=200)
    id_dict = {"msp": msp_id, "energy": energy_id}
    ood_dict = {"msp": msp_ood, "energy": energy_ood}
    res = evaluate_ood(id_dict, ood_dict)
    assert set(res.keys()) == {"msp", "energy"}, res.keys()
    expected_subfields = {"auroc", "fpr95", "aupr", "avg_id", "avg_ood"}
    for method, m in res.items():
        assert set(m.keys()) == expected_subfields, (method, m.keys())
        assert m["auroc"] == 1.0, f"{method} AUROC should be 1.0, got {m['auroc']}"
        assert m["fpr95"] < 1e-6, f"{method} FPR@95 should be 0, got {m['fpr95']}"
    # Sanity check: avg_id / avg_ood are returned in the original (un-negated) units.
    assert res["energy"]["avg_id"] < res["energy"]["avg_ood"], \
        "energy avg_id should be lower than avg_ood (energy is lower-for-ID)"
    print(f"OK evaluate_ood:   msp.auroc={res['msp']['auroc']:.4f}  "
          f"energy.auroc={res['energy']['auroc']:.4f}")


if __name__ == "__main__":
    test_random_scores_auroc_near_half()
    test_perfectly_separated_msp_polarity()
    test_polarity_flip_energy_style()
    test_determinism()
    test_evaluate_ood_glue()
    print("\nOK: all OOD sanity checks passed")
