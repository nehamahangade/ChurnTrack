"""
Batch scoring.

Produces the scored book: one row per live customer with a calibrated churn
probability, a risk band, and the economics needed downstream.  This is the
table the dashboard, the API and the retention optimiser all read from.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churntrack.config import Config, get_config
from churntrack.utils.io import banner, get_logger, load_table, save_table

log = get_logger(__name__)


def load_model(cfg: Config, name: str = "best_model") -> dict:
    path: Path = cfg.models_dir / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Run `make train` first.")
    return joblib.load(path)


def risk_band(prob: float | np.ndarray, cfg: Config) -> np.ndarray:
    """
    Assign Critical/High/Medium/Low.

    Percentile mode (the default) bands by position in the ranked book, which
    keeps cohort sizes stable and actionable regardless of the base rate.
    Probability mode uses absolute cutoffs — correct only if you genuinely
    care about the absolute level rather than the ranking.
    """
    prob = np.asarray(prob, dtype=float)
    method = cfg.retention.get("risk_band_method", "percentile")

    if method == "percentile" and prob.size > 1:
        pct = cfg.retention["risk_band_percentiles"]
        # rank 0 = highest risk
        rank = (-prob).argsort().argsort() / float(prob.size)
        out = np.full(prob.shape, "Low", dtype=object)
        out[rank < pct["Medium"]] = "Medium"
        out[rank < pct["High"]] = "High"
        out[rank < pct["Critical"]] = "Critical"
        return out

    bands = cfg.retention["risk_bands"]
    ordered = sorted(bands.items(), key=lambda kv: -kv[1]["min_prob"])
    out = np.full(prob.shape, "Low", dtype=object)
    assigned = np.zeros(prob.shape, dtype=bool)
    for name, spec in ordered:
        mask = (prob >= spec["min_prob"]) & ~assigned
        out[mask] = name
        assigned |= mask
    return out


def score_book(cfg: Config | None = None, model_name: str = "best_model") -> pd.DataFrame:
    cfg = cfg or get_config()
    banner(log, "STAGE 6 — Scoring the customer book")

    df = load_table(cfg.data_processed / "features_segmented.parquet")
    bundle = load_model(cfg, model_name)
    model, feature_cols = bundle["model"], bundle["feature_cols"]
    log.info(f"scoring {len(df):,} customers with '{bundle['name']}'")

    probs = model.predict_proba(df[feature_cols])[:, 1]

    scored = df[
        [c for c in (
            "customer_id", "plan", "contract_type", "region", "industry",
            "support_tier", "tenure_months", "mrr", "arr",
            "rfm_segment", "behaviour_segment", "churned",
        ) if c in df.columns]
    ].copy()
    scored["churn_probability"] = probs
    scored["risk_band"] = risk_band(probs, cfg)
    scored["risk_decile"] = pd.qcut(
        pd.Series(probs).rank(method="first"), 10, labels=range(10, 0, -1)
    ).astype(int)
    scored["model"] = bundle["name"]
    scored["scored_at"] = pd.Timestamp(cfg.simulation["snapshot_date"])

    dist = scored["risk_band"].value_counts()
    for band in ("Critical", "High", "Medium", "Low"):
        if band in dist:
            sub = scored[scored.risk_band == band]
            log.info(
                f"  {band:9s} n={dist[band]:>6,}  mean P={sub.churn_probability.mean():.3f}  "
                f"MRR=${sub.mrr.sum():>12,.0f}"
            )
    save_table(scored, cfg.data_processed / "scored_customers.parquet")
    log.info(f"scored book written ({len(scored):,} rows)")
    return scored


if __name__ == "__main__":
    score_book()
