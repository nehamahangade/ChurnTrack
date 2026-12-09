"""
Retention economics.

    ⚠️  EVERY NUMBER PRODUCED HERE IS A SIMULATED BUSINESS CASE.

The uplift figures in the playbook are *assumptions*, not measured effects.
Nothing in this module should ever be presented as realised savings. Its
purpose is to answer "if a play works as well as we assume, where should the
budget go?" — a prioritisation question, not a results claim. The only honest
way to turn these into real numbers is the holdout experiment described in
:func:`experiment_design`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churntrack.config import Config, get_config
from churntrack.utils.io import get_logger

log = get_logger(__name__)

DISCLAIMER = (
    "SIMULATED BUSINESS IMPACT — uplift rates are modelling assumptions, "
    "not measured results. Validate with a randomised holdout before claiming savings."
)


def monthly_discount_rate(annual_rate: float) -> float:
    return (1.0 + annual_rate) ** (1.0 / 12.0) - 1.0


def annuity_factor(months: int, monthly_rate: float) -> float:
    """Present value of 1 unit received monthly for `months` months."""
    if monthly_rate <= 0:
        return float(months)
    return float((1 - (1 + monthly_rate) ** -months) / monthly_rate)


def customer_lifetime_value(mrr: pd.Series | np.ndarray, cfg: Config) -> np.ndarray:
    """
    Discounted gross-margin CLV over the configured retention horizon.

    CLV = MRR x gross_margin x annuity_factor(horizon, monthly discount rate)
    """
    r = cfg.retention
    monthly = monthly_discount_rate(float(r["discount_rate_annual"]))
    af = annuity_factor(int(r["expected_remaining_months"]), monthly)
    return np.asarray(mrr, dtype=float) * float(r["gross_margin"]) * af


def add_value_at_risk(scored: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Attach CLV and the three 'at risk' views to a scored book."""
    cfg = cfg or get_config()
    out = scored.copy()
    p = out["churn_probability"].to_numpy(dtype=float)

    out["clv"] = customer_lifetime_value(out["mrr"], cfg)
    out["mrr_at_risk"] = p * out["mrr"]
    out["arr_at_risk"] = p * out["mrr"] * 12.0
    out["clv_at_risk"] = p * out["clv"]
    return out


def portfolio_summary(scored: pd.DataFrame, cfg: Config | None = None) -> dict:
    """Headline revenue-at-risk numbers for the dashboard."""
    cfg = cfg or get_config()
    d = add_value_at_risk(scored, cfg) if "clv_at_risk" not in scored else scored
    horizon = int(cfg.simulation["prediction_horizon_months"])

    by_band = (
        d.groupby("risk_band")
        .agg(
            customers=("customer_id", "size"),
            avg_probability=("churn_probability", "mean"),
            total_mrr=("mrr", "sum"),
            mrr_at_risk=("mrr_at_risk", "sum"),
            arr_at_risk=("arr_at_risk", "sum"),
            clv_at_risk=("clv_at_risk", "sum"),
        )
        .reset_index()
    )
    order = ["Critical", "High", "Medium", "Low"]
    by_band["_o"] = by_band["risk_band"].map({b: i for i, b in enumerate(order)}).fillna(9)
    by_band = by_band.sort_values("_o").drop(columns="_o")

    return {
        "disclaimer": DISCLAIMER,
        "horizon_months": horizon,
        "customers": int(len(d)),
        "total_mrr": float(d["mrr"].sum()),
        "total_arr": float(d["mrr"].sum() * 12),
        "expected_churned_customers": float(d["churn_probability"].sum()),
        "mrr_at_risk": float(d["mrr_at_risk"].sum()),
        "arr_at_risk": float(d["arr_at_risk"].sum()),
        "clv_at_risk": float(d["clv_at_risk"].sum()),
        "pct_arr_at_risk": float(d["arr_at_risk"].sum() / max(d["mrr"].sum() * 12, 1)),
        "by_band": by_band.to_dict("records"),
    }


def experiment_design(scored: pd.DataFrame, cfg: Config | None = None, mde: float = 0.20) -> dict:
    """
    Sample size for the holdout test that would turn assumptions into evidence.

    Two-proportion test, 80% power, alpha 0.05, on the treated population's
    baseline churn rate, detecting a relative reduction of `mde`.
    """
    cfg = cfg or get_config()
    target = scored[scored.risk_band.isin(["Critical", "High"])]
    p0 = float(target["churn_probability"].mean()) if len(target) else 0.1
    p1 = p0 * (1 - mde)
    z_a, z_b = 1.96, 0.84
    pbar = (p0 + p1) / 2
    denom = max((p0 - p1) ** 2, 1e-9)
    n_per_arm = ((z_a + z_b) ** 2 * 2 * pbar * (1 - pbar)) / denom
    return {
        "baseline_churn_rate": round(p0, 4),
        "target_churn_rate": round(p1, 4),
        "minimum_detectable_relative_reduction": mde,
        "required_customers_per_arm": int(np.ceil(n_per_arm)),
        "required_total": int(np.ceil(n_per_arm) * 2),
        "available_high_risk_customers": int(len(target)),
        "feasible": bool(len(target) >= np.ceil(n_per_arm) * 2),
        "note": (
            "Randomise high-risk accounts into treatment/holdout, run the play for one "
            "full churn horizon, then compare realised churn. Until then every uplift "
            "number in this project is an assumption."
        ),
    }
