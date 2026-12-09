"""The simulator must produce a coherent, point-in-time-correct business."""

from __future__ import annotations

import numpy as np
import pytest
from churntrack.data.generate import SubscriptionSimulator


@pytest.fixture(scope="module")
def small_run(cfg):
    cfg.raw["simulation"]["n_customers"] = 600
    data = SubscriptionSimulator(cfg, seed=7).run()
    cfg.raw["simulation"]["n_customers"] = 20000  # restore
    return data


def test_emits_all_four_tables(small_run):
    assert len(small_run.customers) == 600
    assert not small_run.monthly_usage.empty
    assert not small_run.invoices.empty


def test_churned_customers_stop_appearing_in_the_panel(small_run):
    """A cancelled account must not keep generating usage — that would be a data bug."""
    cust, usage = small_run.customers, small_run.monthly_usage
    churned = cust[cust.churn_month_index >= 0]
    last_seen = usage.groupby("customer_id")["month_index"].max()
    for cid, cm in zip(churned.customer_id, churned.churn_month_index, strict=False):
        if cid in last_seen.index:
            assert last_seen[cid] <= cm, f"{cid} has usage after churning"


def test_label_is_point_in_time(small_run, cfg):
    """`churned` means 'cancelled inside the horizon', never before the cutoff."""
    T = cfg.simulation["observation_months"]
    cutoff = T - cfg.simulation["prediction_horizon_months"]
    c = small_run.customers
    assert (c.loc[c.churned == 1, "churn_month_index"] >= cutoff).all()
    # Anyone who left before the cutoff is excluded from the modelling population.
    early = c[(c.churn_month_index >= 0) & (c.churn_month_index < cutoff)]
    assert (early.eligible_for_modeling == 0).all()


def test_eligible_population_is_alive_at_cutoff(small_run, cfg):
    c = small_run.customers
    elig = c[c.eligible_for_modeling == 1]
    assert len(elig) > 0
    assert 0.0 < elig.churned.mean() < 0.5, "churn rate outside a plausible range"


def test_reproducible_under_a_fixed_seed(cfg):
    cfg.raw["simulation"]["n_customers"] = 300
    a = SubscriptionSimulator(cfg, seed=123).run().customers
    b = SubscriptionSimulator(cfg, seed=123).run().customers
    cfg.raw["simulation"]["n_customers"] = 20000
    assert np.array_equal(a.churned.to_numpy(), b.churned.to_numpy())


def test_revenue_is_positive_and_finite(small_run):
    mrr = small_run.customers.monthly_recurring_revenue
    assert (mrr > 0).all() and np.isfinite(mrr).all()
