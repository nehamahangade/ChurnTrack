"""
Retention recommendation engine.

A risk score tells you *who*.  SHAP tells you *why*.  This module answers the
two questions that actually decide where money goes:

    "What should we do for this customer?"   -> play matching
    "Who do we spend the budget on?"         -> constrained optimisation

Play matching
-------------
Each play in the config declares the **driver families** it addresses and a
minimum MRR it makes commercial sense for.  A play is a candidate for a
customer when it addresses at least one of that customer's top SHAP drivers
and clears the MRR floor.  Candidates are then ranked by expected value:

    value_saved = P(churn) x assumed_uplift x CLV
    cost        = fixed cost + (discount % x ARR)
    net         = value_saved - cost
    ROI         = value_saved / cost

Budget allocation
-----------------
With a fixed budget you want the most saved margin per dollar, so the
optimiser is a greedy knapsack on ROI — provably near-optimal here because
each customer takes at most one play and costs are small relative to budget.

    ⚠️  Uplift rates are ASSUMPTIONS. See retention/impact.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churntrack.config import Config, get_config
from churntrack.retention.impact import DISCLAIMER, add_value_at_risk
from churntrack.utils.io import banner, get_logger, load_table, save_json, save_table

log = get_logger(__name__)

EPS = 1e-9


# ==========================================================================
class RetentionRecommender:
    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or get_config()
        self.playbook: dict[str, dict] = self.cfg.retention["playbook"]
        self.campaign = self.cfg.retention["campaign"]

    # ------------------------------------------------------------------
    def play_cost(self, play: dict, arr: np.ndarray) -> np.ndarray:
        """Fixed cost plus any revenue given away as a discount."""
        fixed = float(play.get("cost_per_customer", 0.0))
        disc = float(play.get("discount_pct_of_annual", 0.0))
        return fixed + disc * np.asarray(arr, dtype=float)

    # ------------------------------------------------------------------
    def candidate_table(self, scored: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
        """
        Cross customers with the plays their drivers justify.

        Returns one row per (customer, play) candidate with full economics.
        """
        # Top driver families per customer (already ranked by SHAP contribution)
        d = drivers.copy()
        d["driver_family"] = d["driver_family"].astype(str)

        base = scored.set_index("customer_id")
        rows: list[pd.DataFrame] = []

        for play_id, play in self.playbook.items():
            addresses = set(play.get("addresses", []))
            min_mrr = float(play.get("min_mrr", 0.0))

            # customers whose top drivers intersect this play's remit
            hit = d[d["driver_family"].isin(addresses)]
            if hit.empty:
                continue
            agg = (
                hit.groupby("customer_id")
                .agg(
                    matched_shap=("shap_contribution", "sum"),
                    best_rank=("rank", "min"),
                    matched_drivers=("driver_label", lambda s: ", ".join(dict.fromkeys(s))),
                )
            )
            sub = base.join(agg, how="inner")
            sub = sub[sub["mrr"] >= min_mrr]
            if sub.empty:
                continue

            uplift = float(play["assumed_relative_uplift"])
            cost = self.play_cost(play, sub["arr"].to_numpy())
            p = sub["churn_probability"].to_numpy()
            clv = sub["clv"].to_numpy()

            value_saved = p * uplift * clv
            net = value_saved - cost
            roi = value_saved / np.maximum(cost, EPS)

            rows.append(
                pd.DataFrame(
                    {
                        "customer_id": sub.index,
                        "play_id": play_id,
                        "play_label": play["label"],
                        "assumed_relative_uplift": uplift,
                        "matched_drivers": sub["matched_drivers"].to_numpy(),
                        "matched_shap": sub["matched_shap"].to_numpy(),
                        "driver_rank": sub["best_rank"].to_numpy(),
                        "churn_probability": p,
                        "mrr": sub["mrr"].to_numpy(),
                        "arr": sub["arr"].to_numpy(),
                        "clv": clv,
                        "risk_band": sub["risk_band"].to_numpy(),
                        "cost": cost,
                        "expected_value_saved": value_saved,
                        "net_expected_value": net,
                        "expected_roi": roi,
                        "churn_reduction_pp": p * uplift,
                    }
                )
            )

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    # ------------------------------------------------------------------
    def best_play_per_customer(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Pick each customer's single highest-net-value play."""
        if candidates.empty:
            return candidates
        idx = candidates.groupby("customer_id")["net_expected_value"].idxmax()
        best = candidates.loc[idx].sort_values("net_expected_value", ascending=False)
        return best.reset_index(drop=True)

    # ------------------------------------------------------------------
    def allocate_budget(
        self, best: pd.DataFrame, budget: float | None = None, min_roi: float | None = None
    ) -> pd.DataFrame:
        """
        Greedy knapsack: fund the highest-ROI customers until the budget runs out.

        Only plays clearing `min_expected_roi` are eligible — a play that
        returns less than it costs should never be funded, however risky the
        customer is.
        """
        budget = float(budget if budget is not None else self.campaign["default_budget"])
        min_roi = float(min_roi if min_roi is not None else self.campaign["min_expected_roi"])

        eligible = best[best["expected_roi"] >= min_roi].copy()
        eligible = eligible.sort_values("expected_roi", ascending=False)

        cum = eligible["cost"].cumsum()
        eligible["cumulative_cost"] = cum
        funded = eligible[cum <= budget].copy()
        funded["funded"] = True

        out = best.merge(
            funded[["customer_id", "funded", "cumulative_cost"]], on="customer_id", how="left"
        )
        out["funded"] = out["funded"].fillna(False).infer_objects(copy=False).astype(bool)
        out["priority_rank"] = out["expected_roi"].rank(ascending=False, method="first").astype(int)
        return out.sort_values("expected_roi", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    def campaign_summary(self, allocated: pd.DataFrame, budget: float | None = None) -> dict:
        budget = float(budget if budget is not None else self.campaign["default_budget"])
        f = allocated[allocated["funded"]]
        spend = float(f["cost"].sum())
        saved = float(f["expected_value_saved"].sum())
        return {
            "disclaimer": DISCLAIMER,
            "budget": budget,
            "targeted_customers": int(len(f)),
            "total_customers_considered": int(len(allocated)),
            "spend": spend,
            "budget_utilisation": spend / budget if budget else 0.0,
            "expected_value_saved": saved,
            "expected_net_value": saved - spend,
            "expected_roi": saved / spend if spend else 0.0,
            "expected_customers_saved": float(f["churn_reduction_pp"].sum()),
            "mrr_protected": float((f["churn_reduction_pp"] * f["mrr"]).sum()),
            "arr_protected": float((f["churn_reduction_pp"] * f["arr"]).sum()),
            "by_play": (
                f.groupby(["play_id", "play_label"])
                .agg(
                    customers=("customer_id", "size"),
                    spend=("cost", "sum"),
                    expected_value_saved=("expected_value_saved", "sum"),
                    expected_customers_saved=("churn_reduction_pp", "sum"),
                    avg_roi=("expected_roi", "mean"),
                )
                .reset_index()
                .sort_values("expected_value_saved", ascending=False)
                .to_dict("records")
            ),
            "by_band": (
                f.groupby("risk_band")
                .agg(customers=("customer_id", "size"), spend=("cost", "sum"),
                     expected_value_saved=("expected_value_saved", "sum"))
                .reset_index()
                .to_dict("records")
            ),
        }

    # ------------------------------------------------------------------
    def explain_customer(self, customer_id: str, allocated: pd.DataFrame,
                         drivers: pd.DataFrame) -> dict:
        """Everything a CSM needs for one account, in one payload."""
        row = allocated[allocated.customer_id == customer_id]
        if row.empty:
            return {"customer_id": customer_id, "found": False}
        r = row.iloc[0]
        d = drivers[drivers.customer_id == customer_id].sort_values("rank")
        return {
            "customer_id": customer_id,
            "found": True,
            "churn_probability": float(r["churn_probability"]),
            "risk_band": str(r["risk_band"]),
            "mrr": float(r["mrr"]),
            "clv": float(r["clv"]),
            "value_at_risk": float(r["churn_probability"] * r["clv"]),
            "why": [
                {
                    "rank": int(x["rank"]),
                    "driver": x["driver_label"],
                    "contribution": float(x["shap_contribution"]),
                }
                for _, x in d.iterrows()
            ],
            "recommended_play": {
                "play_id": str(r["play_id"]),
                "label": str(r["play_label"]),
                "addresses": str(r["matched_drivers"]),
                "cost": float(r["cost"]),
                "assumed_relative_uplift": float(r["assumed_relative_uplift"]),
                "expected_value_saved": float(r["expected_value_saved"]),
                "expected_roi": float(r["expected_roi"]),
                "funded_in_current_budget": bool(r["funded"]),
            },
            "disclaimer": DISCLAIMER,
        }


# ==========================================================================
def recommend_and_save(cfg: Config | None = None, budget: float | None = None) -> pd.DataFrame:
    cfg = cfg or get_config()
    banner(log, "STAGE 7 — Retention recommendations & budget allocation")

    scored = load_table(cfg.data_processed / "scored_customers.parquet")
    drivers = load_table(cfg.data_processed / "customer_drivers.parquet")
    scored = add_value_at_risk(scored, cfg)

    rec = RetentionRecommender(cfg)
    candidates = rec.candidate_table(scored, drivers)
    log.info(f"candidate (customer, play) pairs: {len(candidates):,}")

    best = rec.best_play_per_customer(candidates)
    log.info(f"customers with a matched play: {len(best):,}")

    allocated = rec.allocate_budget(best, budget=budget)
    summary = rec.campaign_summary(allocated, budget=budget)

    log.info(
        f"\nBudget ${summary['budget']:,.0f} -> funded {summary['targeted_customers']:,} customers "
        f"| spend ${summary['spend']:,.0f} ({summary['budget_utilisation']:.0%}) "
        f"| expected value saved ${summary['expected_value_saved']:,.0f} "
        f"| ROI {summary['expected_roi']:.2f}x"
    )
    bp = pd.DataFrame(summary["by_play"])
    if not bp.empty:
        log.info("\nAllocation by play:\n" + bp.round(2).to_string(index=False))
    log.warning(DISCLAIMER)

    save_table(candidates, cfg.data_processed / "play_candidates.parquet")
    save_table(allocated, cfg.data_processed / "retention_recommendations.parquet")
    save_json(summary, cfg.reports_dir / "campaign_summary.json")
    log.info("recommendations written")
    return allocated


if __name__ == "__main__":
    recommend_and_save()
