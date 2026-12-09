"""
SHAP explainability.

Prediction without explanation is useless to a retention team: "this account
has a 68% chance of leaving" prompts the immediate question *why*, and the
answer determines which play you run.  A billing failure and a collapsing
adoption curve both produce high risk scores and require completely different
interventions.

This module produces two artefacts:

* **Global importance** — which drivers move churn across the whole book.
  Used for strategy ("our churn is a support problem, not a pricing problem").
* **Per-customer attributions** — the top-N signed drivers for each account.
  These feed directly into the retention recommender, which maps driver
  families onto plays in the playbook.
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from churntrack.config import Config, get_config
from churntrack.utils.io import banner, get_logger, load_table, save_json, save_table

log = get_logger(__name__)

try:
    import shap

    HAS_SHAP = True
except ImportError:  # pragma: no cover
    HAS_SHAP = False
    log.warning("shap not installed — falling back to permutation importance")


# --------------------------------------------------------------------------
# Map engineered feature names onto the *driver families* the playbook knows.
# This is the bridge between "the model says feature X matters" and
# "therefore run retention play Y".
# --------------------------------------------------------------------------
DRIVER_MAP: dict[str, str] = {
    # engagement decline
    "login_decline_3m": "login_frequency_decline",
    "login_trend_3m": "login_frequency_decline",
    "session_trend_3m": "login_frequency_decline",
    "logins_1m": "login_frequency_decline",
    "logins_3m": "login_frequency_decline",
    "logins_mean_1m": "login_frequency_decline",
    "logins_per_seat": "login_frequency_decline",
    "last_month_logins": "login_frequency_decline",
    "avg_monthly_logins": "login_frequency_decline",
    "session_minutes_3m": "login_frequency_decline",
    "last_month_session_minutes": "login_frequency_decline",
    # adoption
    "feature_adoption_low": "feature_adoption_low",
    "feature_adoption_rate": "feature_adoption_low",
    "modules_used_mean_3m": "feature_adoption_low",
    "modules_used_mean_6m": "feature_adoption_low",
    "last_month_feature_modules_used": "feature_adoption_low",
    "onboarding_incomplete": "onboarding_incomplete",
    # seats
    "seat_utilisation": "seats_utilisation_low",
    "seat_utilisation_low": "seats_utilisation_low",
    "last_month_active_seats": "seats_utilisation_low",
    "active_seats_mean_3m": "seats_utilisation_low",
    # support
    "support_tickets_3m": "support_tickets_90d",
    "support_tickets_1m": "support_tickets_90d",
    "lifetime_support_tickets": "support_tickets_90d",
    "high_support_load": "support_tickets_90d",
    "tickets_per_seat_3m": "support_tickets_90d",
    "ticket_urgent_count": "support_tickets_90d",
    "ticket_bug_count": "support_tickets_90d",
    "ticket_avg_first_response_hours": "unresolved_tickets",
    "ticket_unresolved_rate": "unresolved_tickets",
    "unresolved_tickets_mean_3m": "unresolved_tickets",
    "last_month_unresolved_tickets": "unresolved_tickets",
    "has_unresolved_tickets": "unresolved_tickets",
    "max_unresolved_tickets": "unresolved_tickets",
    "ticket_avg_satisfaction": "nps_detractor",
    # sentiment
    "nps_detractor": "nps_detractor",
    "nps_promoter": "nps_detractor",
    "last_month_nps_score": "nps_detractor",
    # billing
    "payment_failures_3m": "payment_failures_90d",
    "payment_failures_1m": "payment_failures_90d",
    "failed_invoice_rate": "payment_failures_90d",
    "failed_invoice_count": "payment_failures_90d",
    "recent_payment_failure": "payment_failures_90d",
    "lifetime_payment_failures": "payment_failures_90d",
    "pays_by_credit_card": "payment_failures_90d",
    "ticket_billing_count": "payment_failures_90d",
    # commercial
    "is_month_to_month": "contract_month_to_month",
    "contract_type": "contract_month_to_month",
    "price_increase_recent": "price_increase_recent",
    "last_month_price_increased": "price_increase_recent",
    "tenure_months": "tenure_protective",
    "tenure_years": "tenure_protective",
    "tenure_months_at_start": "tenure_protective",
}

HUMAN_LABELS: dict[str, str] = {
    "login_frequency_decline": "Declining product usage",
    "feature_adoption_low": "Low feature adoption",
    "onboarding_incomplete": "Incomplete onboarding",
    "seats_utilisation_low": "Unused licensed seats",
    "support_tickets_90d": "High support volume",
    "unresolved_tickets": "Unresolved support issues",
    "nps_detractor": "Negative sentiment / detractor",
    "payment_failures_90d": "Payment failures",
    "contract_month_to_month": "Month-to-month contract",
    "price_increase_recent": "Recent price increase",
    "tenure_protective": "Account tenure",
    "account_value": "Account value / spend profile",
    "firmographics": "Segment & firmographics",
    "other": "Other factors",
}


# Ordered pattern rules — first match wins. Patterns generalise across every
# window suffix (_1m / _3m / _6m / _prior3m) so new features are covered for free.
DRIVER_RULES: list[tuple[tuple[str, ...], str]] = [
    (("unresolved", "first_response"),                       "unresolved_tickets"),
    (("satisfaction", "nps", "detractor", "promoter"),       "nps_detractor"),
    (("payment_fail", "failed_invoice", "credit_card",
      "billing", "recent_payment"),                          "payment_failures_90d"),
    (("support_ticket", "ticket", "high_support"),           "support_tickets_90d"),
    (("contract", "multi_year_discount"),                    "contract_month_to_month"),
    (("price_increase",),                                    "price_increase_recent"),
    (("onboarding",),                                        "onboarding_incomplete"),
    (("seat",),                                              "seats_utilisation_low"),
    (("module", "adoption"),                                 "feature_adoption_low"),
    (("login", "session", "rfm_recency", "rfm_frequency",
      "rfm_score"),                                          "login_frequency_decline"),
    (("tenure", "months_as_customer", "months_observed"),    "tenure_protective"),
    (("mrr", "invoice", "revenue", "arr", "rfm_monetary",
      "plan"),                                               "account_value"),
    (("region", "industry", "channel", "support_tier",
      "behaviour", "rfm_segment", "payment_method"),         "firmographics"),
]


def to_driver_family(feature_name: str) -> str:
    """Resolve a (possibly one-hot expanded) feature name to a driver family."""
    base = feature_name.split("_x0_")[0]
    if base in DRIVER_MAP:
        return DRIVER_MAP[base]
    lowered = base.lower()
    for patterns, family in DRIVER_RULES:
        if any(pat in lowered for pat in patterns):
            return family
    return "other"


# ==========================================================================
class ChurnExplainer:
    """Wraps SHAP for whichever model won, with a permutation fallback."""

    def __init__(self, cfg: Config | None = None, model_name: str = "best_model") -> None:
        self.cfg = cfg or get_config()
        self.model_name = model_name
        bundle = joblib.load(self.cfg.models_dir / f"{model_name}.joblib")
        self.bundle = bundle
        self.calibrated = bundle["model"]
        self.pipeline = bundle["base_pipeline"]
        self.feature_cols = bundle["feature_cols"]
        self.pre = self.pipeline.named_steps["pre"]
        self.clf = self.pipeline.named_steps["clf"]
        self.transformed_names = list(self.pre.get_feature_names_out())
        log.info(
            f"explainer for '{bundle['name']}' — "
            f"{len(self.feature_cols)} raw -> {len(self.transformed_names)} transformed features"
        )

    # ------------------------------------------------------------------
    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pre.transform(X[self.feature_cols]))

    # ------------------------------------------------------------------
    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Return a (n_samples, n_features) SHAP matrix for the positive class."""
        Xt = self._transform(X)
        if not HAS_SHAP:
            return self._permutation_fallback(X, Xt)

        model_type = type(self.clf).__name__
        try:
            if model_type in {"RandomForestClassifier", "XGBClassifier", "GradientBoostingClassifier"}:
                explainer = shap.TreeExplainer(self.clf)
                vals = explainer.shap_values(Xt, check_additivity=False)
            else:
                bg_n = min(int(self.cfg.explainability["shap_background_size"]), len(Xt))
                bg = shap.sample(Xt, bg_n, random_state=self.cfg.seed)
                explainer = shap.LinearExplainer(self.clf, bg)
                vals = explainer.shap_values(Xt)
        except Exception as exc:  # pragma: no cover
            log.warning(f"SHAP failed ({exc}); using permutation fallback")
            return self._permutation_fallback(X, Xt)

        return self._positive_class(vals, Xt.shape)

    # ------------------------------------------------------------------
    @staticmethod
    def _positive_class(vals: Any, shape: tuple[int, int]) -> np.ndarray:
        """Normalise the many shapes SHAP returns into (n_samples, n_features)."""
        if isinstance(vals, list):
            arr = np.asarray(vals[1] if len(vals) > 1 else vals[0])
        else:
            arr = np.asarray(vals)
        if arr.ndim == 3:
            # (n, f, n_classes) -> positive class
            arr = arr[:, :, -1] if arr.shape[-1] <= 4 else arr[:, :, 0]
        if arr.shape != shape:
            arr = arr.reshape(shape)
        return arr

    # ------------------------------------------------------------------
    def _permutation_fallback(self, X: pd.DataFrame, Xt: np.ndarray) -> np.ndarray:
        """Crude per-feature attribution when SHAP is unavailable."""
        from sklearn.inspection import permutation_importance

        # Score against the model's own predictions: we want feature influence,
        # not accuracy, and no labels are available at explanation time.
        imp = permutation_importance(
            self.clf, Xt, self.clf.predict(Xt), n_repeats=3, random_state=self.cfg.seed
        )
        base = imp.importances_mean
        centred = Xt - Xt.mean(axis=0, keepdims=True)
        return centred * base[None, :]

    # ------------------------------------------------------------------
    def global_importance(self, shap_matrix: np.ndarray) -> pd.DataFrame:
        mean_abs = np.abs(shap_matrix).mean(axis=0)
        df = pd.DataFrame(
            {
                "feature": self.transformed_names,
                "mean_abs_shap": mean_abs,
                "driver_family": [to_driver_family(f) for f in self.transformed_names],
            }
        ).sort_values("mean_abs_shap", ascending=False)
        df["importance_pct"] = df["mean_abs_shap"] / df["mean_abs_shap"].sum()
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    def driver_family_importance(self, shap_matrix: np.ndarray) -> pd.DataFrame:
        gi = self.global_importance(shap_matrix)
        fam = (
            gi.groupby("driver_family")["mean_abs_shap"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        fam["share"] = fam["mean_abs_shap"] / fam["mean_abs_shap"].sum()
        fam["label"] = fam["driver_family"].map(HUMAN_LABELS).fillna(fam["driver_family"])
        return fam

    # ------------------------------------------------------------------
    def per_customer_drivers(
        self, X: pd.DataFrame, customer_ids: pd.Series, shap_matrix: np.ndarray, top_n: int | None = None
    ) -> pd.DataFrame:
        """Long table: one row per (customer, driver) for the top-N risk-increasing drivers."""
        top_n = top_n or int(self.cfg.explainability["top_n_drivers_per_customer"])
        names = np.array(self.transformed_names)
        families = np.array([to_driver_family(f) for f in names])

        # Collapse transformed features to driver families first, so a customer's
        # explanation reads "Declining product usage" rather than six correlated columns.
        uniq = sorted(set(families))
        fam_idx = {f: np.where(families == f)[0] for f in uniq}
        fam_matrix = np.column_stack([shap_matrix[:, idx].sum(axis=1) for f, idx in fam_idx.items()])
        fam_names = np.array(list(fam_idx.keys()))

        rows = []
        order = np.argsort(-fam_matrix, axis=1)
        for i in range(fam_matrix.shape[0]):
            for rank, j in enumerate(order[i, :top_n], start=1):
                contrib = float(fam_matrix[i, j])
                if contrib <= 0:
                    continue
                fam = str(fam_names[j])
                rows.append(
                    {
                        "customer_id": customer_ids.iloc[i],
                        "rank": rank,
                        "driver_family": fam,
                        "driver_label": HUMAN_LABELS.get(fam, fam),
                        "shap_contribution": round(contrib, 5),
                    }
                )
        return pd.DataFrame(rows)


# ==========================================================================
def explain_and_save(cfg: Config | None = None, model_name: str = "best_model") -> dict[str, Any]:
    cfg = cfg or get_config()
    banner(log, "STAGE 5 — SHAP explainability")

    df = load_table(cfg.data_processed / "features_segmented.parquet")
    expl = ChurnExplainer(cfg, model_name)

    sample_n = min(int(cfg.explainability["shap_sample_size"]), len(df))
    sample = df.sample(sample_n, random_state=cfg.seed).reset_index(drop=True)
    log.info(f"computing SHAP on {sample_n:,} customers…")

    X = sample[expl.feature_cols]
    shap_matrix = expl.shap_values(X)
    log.info(f"SHAP matrix: {shap_matrix.shape}")

    gi = expl.global_importance(shap_matrix)
    fam = expl.driver_family_importance(shap_matrix)
    drivers = expl.per_customer_drivers(X, sample["customer_id"], shap_matrix)

    log.info("\nTop 12 features by mean |SHAP|:\n" + gi.head(12).round(5).to_string(index=False))
    log.info("\nDriver families:\n" + fam.round(4).to_string(index=False))

    save_table(gi, cfg.reports_dir / "shap_global_importance.parquet")
    save_table(fam, cfg.reports_dir / "shap_driver_families.parquet")
    save_table(drivers, cfg.data_processed / "customer_drivers.parquet")
    np.save(cfg.explainers_dir / "shap_matrix.npy", shap_matrix)
    sample[["customer_id"]].to_parquet(cfg.explainers_dir / "shap_sample_ids.parquet")
    save_json(
        {"model": expl.bundle["name"], "n_explained": int(sample_n),
         "top_driver_families": fam.head(5).to_dict("records")},
        cfg.reports_dir / "shap_summary.json",
    )
    log.info(f"SHAP artefacts written to {cfg.reports_dir}")
    return {"global": gi, "families": fam, "drivers": drivers}


if __name__ == "__main__":
    explain_and_save()
