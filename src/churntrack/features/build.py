"""
Point-in-time feature engineering.

Every feature here is computed from data **strictly before the cutoff month**.
The label lives in the horizon *after* the cutoff.  That separation is the
single most important thing in a churn project: get it wrong and you build a
model with a beautiful AUC that is worthless in production.

Leakage guards
--------------
* ``churn_hazard_true`` (the simulator's latent ground truth) is dropped.
* ``churn_date`` / ``churn_month_index`` are dropped.
* Only ``month_index < cutoff_idx`` rows feed the aggregations.
* Only customers alive at the cutoff enter the modelling table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churntrack.config import Config, get_config
from churntrack.utils.io import banner, get_logger, load_table, save_table

log = get_logger(__name__)

# Columns that must never reach a model.
LEAKY_COLUMNS = {
    "shock_age",
    "churn_hazard_true",
    "churn_date",
    "churn_month_index",
    "is_active_at_snapshot",
    "eligible_for_modeling",
    "last_active_date",
    "signup_date",
    "cohort_month",
}


def _safe_ratio(numer: pd.Series, denom: pd.Series, fill: float = 0.0) -> pd.Series:
    out = numer / denom.replace(0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan).fillna(fill)


def _window_agg(panel: pd.DataFrame, lo: int, hi: int, suffix: str) -> pd.DataFrame:
    """Aggregate the usage panel over month_index in [lo, hi)."""
    w = panel[(panel["month_index"] >= lo) & (panel["month_index"] < hi)]
    g = w.groupby("customer_id")
    out = pd.DataFrame(
        {
            f"logins_{suffix}": g["logins"].sum(),
            f"logins_mean_{suffix}": g["logins"].mean(),
            f"session_minutes_{suffix}": g["session_minutes"].sum(),
            f"active_seats_mean_{suffix}": g["active_seats"].mean(),
            f"modules_used_mean_{suffix}": g["feature_modules_used"].mean(),
            f"support_tickets_{suffix}": g["support_tickets"].sum(),
            f"unresolved_tickets_mean_{suffix}": g["unresolved_tickets"].mean(),
            f"payment_failures_{suffix}": g["payment_failed"].sum(),
            f"months_observed_{suffix}": g["month_index"].nunique(),
        }
    )
    return out


class FeatureBuilder:
    """Builds the modelling table from the four raw tables."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or get_config()
        self.sim = self.cfg.simulation
        self.T = int(self.sim["observation_months"])
        self.horizon = int(self.sim["prediction_horizon_months"])
        self.cutoff_idx = self.T - self.horizon
        self.n_modules = int(self.sim["n_feature_modules"])

    # ------------------------------------------------------------------
    def load_raw(self) -> dict[str, pd.DataFrame]:
        raw = self.cfg.data_raw
        return {
            "customers": load_table(raw / "customers.parquet"),
            "usage": load_table(raw / "monthly_usage.parquet"),
            "tickets": load_table(raw / "support_tickets.parquet"),
            "invoices": load_table(raw / "invoices.parquet"),
        }

    # ------------------------------------------------------------------
    def build(self) -> pd.DataFrame:
        banner(log, "STAGE 2 — Building point-in-time features")
        tables = self.load_raw()
        cust = tables["customers"]
        usage = tables["usage"]
        tickets = tables["tickets"]
        invoices = tables["invoices"]

        cutoff = self.cutoff_idx
        log.info(f"cutoff month_index = {cutoff} (features use months 0..{cutoff - 1})")

        # ---- restrict to pre-cutoff observations ----
        pre = usage[usage["month_index"] < cutoff].copy()
        pre = pre.drop(
            columns=[c for c in ("churn_hazard_true", "shock_age") if c in pre.columns]
        )

        # ---- eligible population ----
        base = cust[cust["eligible_for_modeling"] == 1].copy()
        log.info(f"eligible customers: {len(base):,}")

        # ---- lifetime aggregates ----
        g = pre.groupby("customer_id")
        life = pd.DataFrame(
            {
                "lifetime_logins": g["logins"].sum(),
                "lifetime_session_minutes": g["session_minutes"].sum(),
                "lifetime_support_tickets": g["support_tickets"].sum(),
                "lifetime_payment_failures": g["payment_failed"].sum(),
                "months_as_customer_observed": g["month_index"].nunique(),
                "avg_monthly_logins": g["logins"].mean(),
                "std_monthly_logins": g["logins"].std().fillna(0),
                "max_unresolved_tickets": g["unresolved_tickets"].max(),
            }
        )

        # ---- windowed aggregates: last 1 / 3 / 6 months before cutoff ----
        w1 = _window_agg(pre, cutoff - 1, cutoff, "1m")
        w3 = _window_agg(pre, cutoff - 3, cutoff, "3m")
        w6 = _window_agg(pre, cutoff - 6, cutoff, "6m")
        prior3 = _window_agg(pre, cutoff - 6, cutoff - 3, "prior3m")

        # ---- most recent month snapshot ----
        last = (
            pre.sort_values("month_index")
            .groupby("customer_id")
            .tail(1)
            .set_index("customer_id")[
                [
                    "logins", "session_minutes", "active_seats", "licensed_seats",
                    "feature_modules_used", "unresolved_tickets", "nps_score",
                    "mrr", "price_increased",
                ]
            ]
            .add_prefix("last_month_")
        )

        # ---- support ticket detail ----
        tickets = tickets.copy()
        tickets["month_index"] = (
            tickets["opened_at"].dt.to_period("M").astype(str)
        )
        # Map ticket months onto the simulated index via the usage panel's calendar.
        month_map = (
            usage[["month", "month_index"]]
            .drop_duplicates()
            .assign(key=lambda d: d["month"].dt.to_period("M").astype(str))
            .set_index("key")["month_index"]
        )
        tickets["month_index"] = tickets["month_index"].map(month_map)
        tk_pre = tickets[tickets["month_index"] < cutoff]
        tg = tk_pre.groupby("customer_id")
        ticket_feats = pd.DataFrame(
            {
                "ticket_unresolved_rate": 1 - tg["resolved"].mean(),
                "ticket_avg_first_response_hours": tg["first_response_hours"].mean(),
                "ticket_avg_satisfaction": tg["satisfaction_score"].mean(),
                "ticket_urgent_count": tg["priority"].apply(lambda s: (s == "Urgent").sum()),
                "ticket_billing_count": tg["category"].apply(lambda s: (s == "Billing").sum()),
                "ticket_bug_count": tg["category"].apply(lambda s: (s == "Bug report").sum()),
            }
        )

        # ---- billing / invoices ----
        invoices = invoices.copy()
        invoices["month_index"] = invoices["invoice_date"].dt.to_period("M").astype(str).map(month_map)
        inv_pre = invoices[invoices["month_index"] < cutoff]
        ig = inv_pre.groupby("customer_id")
        billing = pd.DataFrame(
            {
                "total_invoiced": ig["amount"].sum(),
                "avg_invoice_amount": ig["amount"].mean(),
                "failed_invoice_count": ig["status"].apply(lambda s: (s == "failed").sum()),
                "invoice_count": ig["amount"].size(),
            }
        )
        billing["failed_invoice_rate"] = _safe_ratio(
            billing["failed_invoice_count"], billing["invoice_count"]
        )

        # ---- assemble ----
        df = (
            base.set_index("customer_id")
            .join([life, w1, w3, w6, prior3, last, ticket_feats, billing], how="left")
            .reset_index()
        )

        # ---- derived behavioural signals (the ones the hazard actually uses) ----
        df["tenure_months"] = df["tenure_months_at_start"] + cutoff
        df["tenure_years"] = df["tenure_months"] / 12.0

        df["login_trend_3m"] = _safe_ratio(
            df["logins_3m"], df["logins_prior3m"], fill=1.0
        )
        df["login_decline_3m"] = (1 - df["login_trend_3m"]).clip(lower=0, upper=1)
        df["session_trend_3m"] = _safe_ratio(
            df["session_minutes_3m"], df["session_minutes_prior3m"], fill=1.0
        )
        df["seat_utilisation"] = _safe_ratio(
            df["last_month_active_seats"], df["last_month_licensed_seats"], fill=0.0
        ).clip(0, 1)
        df["seat_utilisation_low"] = 1 - df["seat_utilisation"]
        df["feature_adoption_rate"] = (
            df["last_month_feature_modules_used"] / self.n_modules
        ).clip(0, 1)
        df["feature_adoption_low"] = 1 - df["feature_adoption_rate"]
        df["logins_per_seat"] = _safe_ratio(df["logins_1m"], df["last_month_licensed_seats"])
        df["tickets_per_seat_3m"] = _safe_ratio(
            df["support_tickets_3m"], df["last_month_licensed_seats"]
        )
        df["nps_detractor"] = (df["last_month_nps_score"] <= 6).astype(int)
        df["nps_promoter"] = (df["last_month_nps_score"] >= 9).astype(int)
        df["is_month_to_month"] = (df["contract_type"] == "Month-to-month").astype(int)
        df["pays_by_credit_card"] = (df["payment_method"] == "Credit card").astype(int)
        df["price_increase_recent"] = (
            pre.sort_values("month_index")
            .groupby("customer_id")["price_increased"]
            .apply(lambda s: s.tail(6).max())
            .reindex(df["customer_id"])
            .fillna(0)
            .to_numpy()
        )
        df["onboarding_incomplete"] = (
            df["modules_used_mean_6m"] / self.n_modules < 0.35
        ).astype(int)
        df["high_support_load"] = (df["support_tickets_3m"] >= 4).astype(int)
        df["has_unresolved_tickets"] = (df["last_month_unresolved_tickets"] > 0.5).astype(int)
        df["recent_payment_failure"] = (df["payment_failures_3m"] > 0).astype(int)

        # Revenue economics carried alongside (used by the impact model, not the classifier)
        df["mrr"] = df["last_month_mrr"].fillna(df["monthly_recurring_revenue"])
        df["arr"] = df["mrr"] * 12

        # ---- cleanup ----
        df = df.drop(columns=[c for c in LEAKY_COLUMNS if c in df.columns])
        numeric = df.select_dtypes(include=[np.number]).columns
        df[numeric] = df[numeric].fillna(0)

        target = self.cfg.features["target_column"]
        log.info(f"feature table: {df.shape[0]:,} rows x {df.shape[1]} columns")
        log.info(f"churn rate: {df[target].mean():.2%}")
        self._assert_no_leakage(df)
        return df

    # ------------------------------------------------------------------
    @staticmethod
    def _assert_no_leakage(df: pd.DataFrame) -> None:
        """Fail loudly if a known-leaky column survived into the feature table."""
        found = LEAKY_COLUMNS.intersection(df.columns)
        if found:
            raise RuntimeError(f"Leakage guard tripped — leaky columns present: {sorted(found)}")
        log.info("leakage guard: OK (no ground-truth columns in feature table)")


def build_and_save(cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or get_config()
    df = FeatureBuilder(cfg).build()
    path = save_table(df, cfg.data_processed / "features.parquet")
    log.info(f"features written to {path}")
    return df


if __name__ == "__main__":
    build_and_save()
