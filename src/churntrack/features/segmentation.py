"""
Customer segmentation.

Two complementary views, because they answer different questions:

* **RFM segmentation** — a business-legible grid (Recency / Frequency /
  Monetary) that a retention manager can act on without understanding the
  model.  "Cannot Lose Them" means something to a CRO; "cluster 3" does not.
* **K-Means behavioural clusters** — an unsupervised view over engagement and
  support signals, used to spot structure RFM misses (e.g. heavy users who
  are drowning in tickets).

Segments are *descriptive*, not predictive.  They are used to slice risk and
to choose which retention play fits a customer's profile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from churntrack.config import Config, get_config
from churntrack.utils.io import banner, get_logger, load_table, save_table

log = get_logger(__name__)

CLUSTER_FEATURES = [
    "logins_3m",
    "session_minutes_3m",
    "feature_adoption_rate",
    "seat_utilisation",
    "support_tickets_3m",
    "ticket_unresolved_rate",
    "tenure_months",
    "mrr",
    "login_decline_3m",
]


def _quantile_score(s: pd.Series, q: int, *, reverse: bool = False) -> pd.Series:
    """Rank into 1..q buckets; ``reverse=True`` means low values score high."""
    try:
        scores = pd.qcut(s.rank(method="first"), q=q, labels=range(1, q + 1)).astype(int)
    except ValueError:  # too few distinct values
        scores = pd.Series(np.ceil(s.rank(pct=True) * q).clip(1, q).astype(int), index=s.index)
    return (q + 1 - scores) if reverse else scores


def add_rfm(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Attach R/F/M scores and a named RFM segment."""
    q = int(cfg.segmentation["rfm_quantiles"])
    out = df.copy()

    # Recency proxy: how recently the account was genuinely engaged.
    # Low recent logins == "stale", so reverse the scale.
    recency_raw = out["logins_1m"].astype(float)
    out["rfm_recency_score"] = _quantile_score(recency_raw, q)
    out["rfm_frequency_score"] = _quantile_score(out["logins_3m"].astype(float), q)
    out["rfm_monetary_score"] = _quantile_score(out["mrr"].astype(float), q)
    out["rfm_score"] = (
        out["rfm_recency_score"] * 100
        + out["rfm_frequency_score"] * 10
        + out["rfm_monetary_score"]
    )

    r, f, m = (
        out["rfm_recency_score"],
        out["rfm_frequency_score"],
        out["rfm_monetary_score"],
    )

    # Evaluated top-down; first match wins.
    segment = pd.Series("Needs Attention", index=out.index, dtype=object)
    rules = [
        ("Champions", (r >= 4) & (f >= 4) & (m >= 4)),
        ("Cannot Lose Them", (r <= 2) & (f >= 4) & (m >= 4)),
        ("At Risk", (r <= 2) & (f >= 3) & (m >= 3)),
        ("Loyal", (r >= 3) & (f >= 3) & (m >= 3)),
        ("Potential Loyalist", (r >= 4) & (f >= 2) & (m >= 2)),
        ("Hibernating", (r <= 2) & (f <= 2)),
        ("New / Low Engagement", (r >= 3) & (f <= 2)),
    ]
    assigned = pd.Series(False, index=out.index)
    for name, mask in rules:
        take = mask & ~assigned
        segment[take] = name
        assigned |= take
    out["rfm_segment"] = segment
    return out


def add_behavioural_clusters(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, KMeans, StandardScaler]:
    """K-Means over engagement + support signals."""
    k = int(cfg.segmentation["kmeans_clusters"])
    feats = [c for c in CLUSTER_FEATURES if c in df.columns]
    X = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=float)

    scaler = StandardScaler().fit(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=cfg.seed).fit(scaler.transform(X))

    out = df.copy()
    out["behaviour_cluster"] = km.labels_

    # Give clusters human names based on their centroid profile.
    centroids = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=feats)
    names = {}
    for i, row in centroids.iterrows():
        engaged = row.get("logins_3m", 0) >= centroids["logins_3m"].median()
        valuable = row.get("mrr", 0) >= centroids["mrr"].median()
        strained = row.get("support_tickets_3m", 0) >= centroids["support_tickets_3m"].median()
        declining = row.get("login_decline_3m", 0) >= centroids["login_decline_3m"].median()
        if valuable and engaged and not strained:
            names[i] = "Power Accounts"
        elif valuable and strained:
            names[i] = "High-Value / High-Friction"
        elif declining and engaged:
            names[i] = "Cooling Off"
        elif not engaged and not valuable:
            names[i] = "Low-Touch SMB"
        else:
            names[i] = "Steady Mid-Market"
    # Disambiguate duplicate names
    seen: dict[str, int] = {}
    for i in list(names):
        base = names[i]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            names[i] = f"{base} {seen[base]}"
    out["behaviour_segment"] = out["behaviour_cluster"].map(names)
    log.info("behavioural clusters: " + ", ".join(f"{v} (n={int((km.labels_==k_).sum())})" for k_, v in names.items()))
    return out, km, scaler


def segment_and_save(cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or get_config()
    banner(log, "STAGE 3 — Customer segmentation (RFM + behavioural clusters)")
    df = load_table(cfg.data_processed / "features.parquet")

    df = add_rfm(df, cfg)
    df, _km, _scaler = add_behavioural_clusters(df, cfg)

    target = cfg.features["target_column"]
    summary = (
        df.groupby("rfm_segment")
        .agg(
            customers=("customer_id", "size"),
            churn_rate=(target, "mean"),
            avg_mrr=("mrr", "mean"),
            total_mrr=("mrr", "sum"),
        )
        .sort_values("churn_rate", ascending=False)
    )
    log.info("\n" + summary.round(3).to_string())

    save_table(df, cfg.data_processed / "features_segmented.parquet")
    save_table(summary.reset_index(), cfg.data_processed / "segment_summary.parquet")
    log.info(f"segmented features written to {cfg.data_processed}")
    return df


if __name__ == "__main__":
    segment_and_save()
