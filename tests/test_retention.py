"""Retention economics must be internally consistent and never oversold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from churntrack.retention.impact import (
    DISCLAIMER,
    annuity_factor,
    customer_lifetime_value,
    experiment_design,
    monthly_discount_rate,
    portfolio_summary,
)
from churntrack.retention.recommend import RetentionRecommender


def test_annuity_discounts_future_money():
    r = monthly_discount_rate(0.10)
    assert 0 < r < 0.01
    af = annuity_factor(24, r)
    assert af < 24, "discounting must reduce the value of future months"
    assert af > 20


def test_clv_scales_with_revenue_and_respects_margin(cfg):
    clv = customer_lifetime_value(pd.Series([100.0, 200.0]), cfg)
    assert np.isclose(clv[1] / clv[0], 2.0)
    assert clv[0] < 100 * 24, "CLV must be margin-adjusted and discounted"


def test_value_at_risk_never_exceeds_total_value(scored, cfg):
    s = portfolio_summary(scored, cfg)
    assert 0 < s["arr_at_risk"] < s["total_arr"]
    assert 0 <= s["pct_arr_at_risk"] < 1


def test_every_money_payload_carries_the_disclaimer(scored, cfg):
    assert portfolio_summary(scored, cfg)["disclaimer"] == DISCLAIMER


def test_budget_is_never_exceeded(scored, drivers, cfg):
    from churntrack.retention.impact import add_value_at_risk
    s = add_value_at_risk(scored, cfg)
    rec = RetentionRecommender(cfg)
    cand = rec.candidate_table(s, drivers)
    best = rec.best_play_per_customer(cand)
    for budget in (10_000, 75_000, 250_000):
        alloc = rec.allocate_budget(best, budget=budget)
        spend = alloc[alloc.funded].cost.sum()
        assert spend <= budget + 1e-6, f"overspent at budget {budget}"


def test_only_positive_roi_plays_get_funded(scored, drivers, cfg):
    from churntrack.retention.impact import add_value_at_risk
    s = add_value_at_risk(scored, cfg)
    rec = RetentionRecommender(cfg)
    best = rec.best_play_per_customer(rec.candidate_table(s, drivers))
    alloc = rec.allocate_budget(best, budget=150_000, min_roi=1.0)
    assert (alloc[alloc.funded].expected_roi >= 1.0).all()


def test_each_customer_gets_at_most_one_play(scored, drivers, cfg):
    from churntrack.retention.impact import add_value_at_risk
    s = add_value_at_risk(scored, cfg)
    rec = RetentionRecommender(cfg)
    best = rec.best_play_per_customer(rec.candidate_table(s, drivers))
    assert best.customer_id.is_unique


def test_recommended_play_addresses_a_real_driver(scored, drivers, cfg):
    """A play must never be recommended for a driver the customer doesn't have."""
    from churntrack.retention.impact import add_value_at_risk
    s = add_value_at_risk(scored, cfg)
    rec = RetentionRecommender(cfg)
    best = rec.best_play_per_customer(rec.candidate_table(s, drivers)).head(200)
    for _, row in best.iterrows():
        owned = set(drivers[drivers.customer_id == row.customer_id].driver_family)
        addressed = set(cfg.retention["playbook"][row.play_id]["addresses"])
        assert owned & addressed, f"{row.customer_id}: play does not match any driver"


def test_experiment_design_is_honest_about_feasibility(scored, cfg):
    ed = experiment_design(scored, cfg, mde=0.20)
    assert ed["required_customers_per_arm"] > 0
    assert isinstance(ed["feasible"], bool)
    # Smaller detectable effects must require more samples, never fewer.
    assert (experiment_design(scored, cfg, mde=0.10)["required_customers_per_arm"]
            > ed["required_customers_per_arm"])
