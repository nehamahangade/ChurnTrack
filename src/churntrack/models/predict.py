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
        raise FileNotFoundError(f"Model not found: {path}. Run `python scripts/run_pipeline.py --only train` first.")
    return joblib.load(path)


# Probabilities are rounded to this many decimals before ranking. A random
# forest averages over trees in parallel, so summation order is not fixed and
# two identical runs can differ by ~1e-14. That noise is meaningless, but
# percentile banding turns it into visible churn: ties get reshuffled and
# accounts sitting on a band boundary flip. 12 decimals is far below any real
# difference in a calibrated probability and far above the noise floor.
_RANK_PRECISION = 12


def descending_rank(
    prob: np.ndarray, tie_breaker: np.ndarray | None = None
) -> np.ndarray:
    """
    Rank accounts by risk, 0 = riskiest, deterministically.

    Ties are broken by `tie_breaker` (pass customer_id) rather than by sort
    order, so the same inputs always produce the same ranking — on any
    machine, in any thread count, in any row order.
    """
    prob = np.asarray(prob, dtype=float)
    key = np.round(prob, _RANK_PRECISION)
    if tie_breaker is None:
        tie_breaker = np.arange(prob.size)
    # lexsort: last key is primary. Negate so the highest probability ranks 0.
    order = np.lexsort((np.asarray(tie_breaker), -key))
    rank = np.empty(prob.size, dtype=np.int64)
    rank[order] = np.arange(prob.size)
    return rank


def risk_band(
    prob: float | np.ndarray,
    cfg: Config,
    tie_breaker: np.ndarray | None = None,
) -> np.ndarray:
    """
    Assign Critical/High/Medium/Low.

    Percentile mode (the default) bands by position in the ranked book, which
    keeps cohort sizes stable and actionable regardless of the base rate.
    Probability mode uses absolute cutoffs — correct only if you genuinely
    care about the absolute level rather than the ranking.

    Pass `tie_breaker` (customer_id) to make the banding reproducible; see
    `descending_rank`.
    """
    prob = np.asarray(prob, dtype=float)
    method = cfg.retention.get("risk_band_method", "percentile")

    if method == "percentile" and prob.size > 1:
        pct = cfg.retention["risk_band_percentiles"]
        # rank 0 = highest risk
        rank = descending_rank(prob, tie_breaker) / float(prob.size)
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
    # customer_id breaks ties, so band and decile are reproducible run to run.
    ids = scored["customer_id"].to_numpy()
    scored["risk_band"] = risk_band(probs, cfg, tie_breaker=ids)
    # Same ranking, flipped to ascending, so decile 1 is the riskiest tenth.
    ascending = (len(probs) - 1) - descending_rank(probs, ids)
    scored["risk_decile"] = pd.qcut(
        ascending, 10, labels=range(10, 0, -1)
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
