"""A model that cannot beat the base rate is not worth deploying."""

from __future__ import annotations

import numpy as np
from churntrack.models.predict import descending_rank, risk_band
from churntrack.models.train import evaluate, lift_at_k, recall_at_k


def test_lift_of_a_perfect_ranker():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    perfect = np.array([.99, .98, .1, .1, .1, .1, .1, .1, .1, .1])
    assert lift_at_k(y, perfect, 0.2) == 5.0        # 2/10 base rate -> 10/10 in top 20%
    assert recall_at_k(y, perfect, 0.2) == 1.0


def test_lift_of_a_random_ranker_is_about_one():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.1).astype(int)
    assert 0.6 < lift_at_k(y, rng.random(5000), 0.1) < 1.6


def test_evaluate_returns_the_expected_metric_set():
    rng = np.random.default_rng(1)
    y = (rng.random(800) < 0.2).astype(int)
    p = np.clip(y * 0.45 + rng.random(800) * 0.5, 0, 1)
    m = evaluate(y, p, 0.4)
    for key in ("roc_auc", "pr_auc", "brier", "precision", "recall", "f1", "lift@10%"):
        assert key in m and np.isfinite(m[key])
    assert m["roc_auc"] > 0.6


def test_trained_model_beats_random(cfg):
    import json
    path = cfg.reports_dir / "model_metrics.json"
    if not path.exists():
        import pytest
        pytest.skip("models not trained — run `python scripts/run_pipeline.py --only train`")
    m = json.loads(path.read_text())
    for name, metrics in m["metrics"].items():
        assert metrics["roc_auc"] > 0.65, f"{name} barely beats chance"
        assert metrics["pr_auc"] > m["churn_rate"], f"{name} PR-AUC below base rate"
        assert metrics["lift@10%"] > 1.5, f"{name} has no useful lift"


def test_probabilities_are_calibrated_enough_for_money_math(scored):
    """Revenue-at-risk is P x value, so the mean predicted P must track reality."""
    predicted = scored.churn_probability.mean()
    actual = scored.churned.mean()
    assert abs(predicted - actual) < 0.04, (
        f"mean P={predicted:.3f} vs actual={actual:.3f} — calibration too far off "
        "for revenue-at-risk arithmetic"
    )


# ---------------------------------------------------------------------------
# Reproducibility of risk banding
#
# A random forest averages trees in parallel, so two identical runs can differ
# by ~1e-14. Percentile banding amplifies that into visible churn unless ties
# are broken deterministically: before this was fixed, 622 of 11,145 accounts
# (5.6%) changed band between two runs of the same pipeline.
# ---------------------------------------------------------------------------


def test_ties_are_broken_by_customer_id_not_by_position():
    """Equal probabilities must rank by id, whatever order they arrive in."""
    probs = np.array([0.5, 0.5, 0.5, 0.5])
    ids = np.array(["CUST-004", "CUST-001", "CUST-003", "CUST-002"])
    rank = descending_rank(probs, ids)
    # CUST-001 is the lowest id, so it takes rank 0.
    assert list(ids[np.argsort(rank)]) == [
        "CUST-001", "CUST-002", "CUST-003", "CUST-004",
    ]


def test_ranking_survives_row_reordering():
    """Shuffling the input must not change any account's rank."""
    rng = np.random.default_rng(0)
    probs = rng.choice([0.1, 0.2, 0.3], size=200)  # heavy ties, as a forest gives
    ids = np.array([f"CUST-{i:04d}" for i in range(200)])

    base = dict(zip(ids, descending_rank(probs, ids), strict=False))
    order = rng.permutation(200)
    shuffled = dict(zip(ids[order], descending_rank(probs[order], ids[order]), strict=False))

    assert base == shuffled


def test_floating_point_noise_does_not_move_anyone(cfg):
    """A 1e-14 perturbation — real run-to-run noise — must change no band."""
    rng = np.random.default_rng(1)
    probs = rng.choice(np.linspace(0.01, 0.9, 40), size=2000)
    ids = np.array([f"CUST-{i:04d}" for i in range(2000)])

    clean = risk_band(probs, cfg, tie_breaker=ids)
    noisy = risk_band(probs + rng.uniform(-1e-14, 1e-14, 2000), cfg, tie_breaker=ids)

    assert (clean == noisy).all()


def test_scored_book_bands_are_stable_across_runs(scored):
    """The real book: re-banding the saved probabilities reproduces the file."""
    from churntrack.config import get_config

    ids = scored["customer_id"].to_numpy()
    probs = scored["churn_probability"].to_numpy()
    rebanded = risk_band(probs, get_config(), tie_breaker=ids)
    assert (rebanded == scored["risk_band"].to_numpy()).all()
