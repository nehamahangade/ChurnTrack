"""A model that cannot beat the base rate is not worth deploying."""

from __future__ import annotations

import numpy as np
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
        pytest.skip("models not trained — run `make train`")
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
