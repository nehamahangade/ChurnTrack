"""
Synthetic subscription-business data generator.

Why synthetic?  A public churn CSV gives you one flat table with no time
dimension, which makes it impossible to build honest point-in-time features or
a credible revenue-at-risk model.  Here we instead simulate the *business*:

    customers  ->  monthly usage  ->  support tickets  ->  invoices  ->  churn

Churn is produced by a **latent discrete-time hazard model**.  Each month a
customer's log-odds of cancelling is a weighted sum of observable behavioural
drivers (declining logins, unresolved tickets, failed payments, low feature
adoption, month-to-month contract, ...).  Because the causal structure is real
and known, SHAP has true signal to recover and the retention playbook can be
mapped back to drivers that genuinely move the hazard.

Point-in-time correctness
-------------------------
The simulator runs for ``observation_months``.  A **cutoff** is placed
``prediction_horizon_months`` before the end.  Features may only use data
strictly before the cutoff; the label is "cancelled during the horizon after
the cutoff".  Customers who had already churned before the cutoff are excluded
from the modelling population, exactly as they would be in production.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from churntrack.config import Config, get_config
from churntrack.utils.io import banner, get_logger, save_table, set_seed

log = get_logger(__name__)

REGIONS = ["North America", "EMEA", "APAC", "LATAM"]
REGION_SHARE = [0.46, 0.29, 0.17, 0.08]
INDUSTRIES = ["Technology", "Retail", "Healthcare", "Finance", "Education", "Manufacturing"]
CHANNELS = ["Organic Search", "Paid Ads", "Partner/Reseller", "Outbound Sales", "Referral"]
CHANNEL_SHARE = [0.27, 0.21, 0.16, 0.22, 0.14]
PAYMENT_METHODS = ["Credit card", "ACH / Direct debit", "Invoice (NET-30)", "PayPal"]
PAYMENT_SHARE = [0.52, 0.21, 0.19, 0.08]
SUPPORT_TIERS = ["Standard", "Priority", "Dedicated CSM"]
TICKET_CATEGORIES = [
    "Billing", "Bug report", "How-to question", "Outage", "Feature request", "Integration",
]


@dataclass
class GeneratedData:
    """Container for the four raw tables the simulator emits."""

    customers: pd.DataFrame
    monthly_usage: pd.DataFrame
    support_tickets: pd.DataFrame
    invoices: pd.DataFrame

    def summary(self) -> dict[str, int]:
        return {
            "customers": len(self.customers),
            "monthly_usage_rows": len(self.monthly_usage),
            "support_tickets": len(self.support_tickets),
            "invoices": len(self.invoices),
        }


# ==========================================================================
#  Helpers
# ==========================================================================
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _choice(rng: np.random.Generator, options: list[str], p: list[float], n: int) -> np.ndarray:
    return rng.choice(options, size=n, p=np.array(p) / np.sum(p))


# ==========================================================================
#  Main generator
# ==========================================================================
class SubscriptionSimulator:
    """Simulates a subscription business and its churn process."""

    def __init__(self, cfg: Config | None = None, seed: int | None = None) -> None:
        self.cfg = cfg or get_config()
        self.sim = self.cfg.simulation
        self.seed = seed if seed is not None else self.cfg.seed
        set_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        self.n = int(self.sim["n_customers"])
        self.T = int(self.sim["observation_months"])
        self.horizon = int(self.sim["prediction_horizon_months"])
        self.n_modules = int(self.sim["n_feature_modules"])
        self.snapshot = pd.Timestamp(self.sim["snapshot_date"])
        # Month 0 is the oldest simulated month; month T-1 ends at the snapshot.
        self.month_starts = pd.date_range(
            end=self.snapshot, periods=self.T, freq="MS", normalize=True
        )
        self.cutoff_idx = self.T - self.horizon
        self.cutoff_date = self.month_starts[self.cutoff_idx]
        self.w = self.sim["hazard_weights"]

    # ------------------------------------------------------------------
    # 1. Static customer attributes
    # ------------------------------------------------------------------
    def _static_attributes(self) -> pd.DataFrame:
        rng, n = self.rng, self.n

        plans = self.sim["plans"]
        plan_names = list(plans.keys())
        plan_share = [plans[p]["share"] for p in plan_names]
        plan = _choice(rng, plan_names, plan_share, n)

        base_mrr = np.array([plans[p]["mrr"] for p in plan], dtype=float)
        licensed_seats = np.array([plans[p]["seats"] for p in plan], dtype=float)
        # Enterprise deals vary in size; add negotiated variation.
        seat_multiplier = rng.lognormal(mean=0.0, sigma=0.35, size=n).clip(0.4, 3.5)
        licensed_seats = np.ceil(licensed_seats * seat_multiplier)
        mrr = base_mrr * (0.85 + 0.3 * rng.random(n)) * np.sqrt(seat_multiplier)
        mrr = np.round(mrr, 2)

        contracts = self.sim["contracts"]
        contract = _choice(rng, list(contracts.keys()), list(contracts.values()), n)

        # Tenure at the START of the observation window (months already served).
        tenure_start = rng.gamma(shape=2.0, scale=9.0, size=n).clip(0, 72).astype(int)
        signup_date = self.month_starts[0] - pd.to_timedelta(tenure_start * 30, unit="D")

        # Latent engagement propensity: the customer's "natural" health level.
        engagement = rng.beta(a=2.6, b=2.0, size=n)
        # Onboarding completion: strongly influenced by channel and plan size.
        onboarding_score = (0.35 + 0.55 * engagement + 0.1 * rng.random(n)).clip(0, 1)

        df = pd.DataFrame(
            {
                "customer_id": [f"CUST-{i:06d}" for i in range(1, n + 1)],
                "plan": plan,
                "contract_type": contract,
                "licensed_seats": licensed_seats,
                "monthly_recurring_revenue": mrr,
                "signup_date": signup_date,
                "tenure_months_at_start": tenure_start,
                "region": _choice(rng, REGIONS, REGION_SHARE, n),
                "industry": rng.choice(INDUSTRIES, size=n),
                "acquisition_channel": _choice(rng, CHANNELS, CHANNEL_SHARE, n),
                "payment_method": _choice(rng, PAYMENT_METHODS, PAYMENT_SHARE, n),
                "support_tier": np.where(
                    mrr > 300, "Dedicated CSM", np.where(mrr > 120, "Priority", "Standard")
                ),
                "has_multi_year_discount": (contract == "Two year").astype(int),
                "_engagement": engagement,
                "_onboarding_score": onboarding_score,
            }
        )
        return df

    # ------------------------------------------------------------------
    # 2. Month-by-month behavioural simulation + hazard
    # ------------------------------------------------------------------
    def _simulate_panel(self, cust: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        rng, n, T = self.rng, self.n, self.T
        w = self.w

        engagement = cust["_engagement"].to_numpy()
        onboarding = cust["_onboarding_score"].to_numpy()
        seats = cust["licensed_seats"].to_numpy()
        mrr0 = cust["monthly_recurring_revenue"].to_numpy()
        tenure0 = cust["tenure_months_at_start"].to_numpy()
        m2m = (cust["contract_type"].to_numpy() == "Month-to-month").astype(float)
        cc = (cust["payment_method"].to_numpy() == "Credit card").astype(float)

        # Region-level competitive pressure (a shared shock, like a rival's launch).
        region_pressure = {r: rng.normal(0, 1) for r in REGIONS}
        pressure = cust["region"].map(region_pressure).to_numpy()

        # Per-customer engagement trend: some accounts are quietly decaying.
        trend = rng.normal(loc=-0.004, scale=0.035, size=n)

        # Storage for the panel
        rows: list[dict] = []
        tickets: list[dict] = []
        invoices: list[dict] = []

        active = np.ones(n, dtype=bool)
        churn_month = np.full(n, -1, dtype=int)
        open_tickets = np.zeros(n)
        price_increase_month = np.full(n, -99)
        mrr_now = mrr0.copy()
        # ~18% of accounts see a price rise at some point in the window.
        gets_increase = rng.random(n) < 0.18
        increase_at = rng.integers(3, T, size=n)

        # Rolling histories for 90-day style windows
        hist_logins: list[np.ndarray] = []
        hist_tickets: list[np.ndarray] = []
        hist_payfail: list[np.ndarray] = []

        nps = np.clip(rng.normal(7.2, 2.0, size=n) + 2.5 * (engagement - 0.5), 0, 10)

        # Deterioration shocks: -1 means "no shock yet", otherwise months elapsed.
        shock_age = np.full(n, -1, dtype=int)
        shock_p = float(self.sim.get("shock_monthly_prob", 0.0))
        shock_decay = float(self.sim.get("shock_decay", 1.0))
        shock_w = float(self.sim.get("shock_hazard_weight", 0.0))

        for t in range(T):
            month = self.month_starts[t]

            # ---- apply scheduled price increase ----
            bump = gets_increase & (increase_at == t) & active
            mrr_now = np.where(bump, np.round(mrr_now * rng.uniform(1.05, 1.18, size=n), 2), mrr_now)
            price_increase_month = np.where(bump, t, price_increase_month)

            # ---- deterioration shocks ----
            newly_shocked = active & (shock_age < 0) & (rng.random(n) < shock_p)
            shock_age = np.where(newly_shocked, 0, np.where(shock_age >= 0, shock_age + 1, -1))
            shock_mult = np.where(shock_age >= 0, shock_decay ** (shock_age + 1), 1.0)

            # ---- engagement state this month ----
            drift = 1.0 + trend * t
            health = np.clip(
                engagement * drift * shock_mult + rng.normal(0, 0.05, size=n), 0.02, 1.0
            )

            # ---- observable behaviour ----
            login_lambda = np.clip(2.0 + 34.0 * health * np.log1p(seats) / 3.0, 0.5, None)
            logins = rng.poisson(login_lambda)

            active_seats = np.minimum(
                seats, rng.binomial(seats.astype(int), np.clip(health * 0.95, 0.01, 0.99))
            ).astype(float)

            modules_used = rng.binomial(
                self.n_modules, np.clip(0.25 + 0.6 * health * onboarding, 0.02, 0.98)
            ).astype(float)

            session_minutes = np.round(logins * rng.gamma(3.0, 7.0 + 12 * health, size=n) / 3.0, 1)

            # Support tickets rise as health falls.
            ticket_lambda = np.clip(0.35 + 1.9 * (1 - health) + 0.25 * np.log1p(seats) / 3, 0.02, None)
            n_tickets = rng.poisson(ticket_lambda)

            # Some tickets go unresolved; worse for Standard tier.
            tier_penalty = np.where(cust["support_tier"].to_numpy() == "Standard", 0.34, 0.16)
            new_unresolved = rng.binomial(n_tickets, tier_penalty)
            open_tickets = np.maximum(0, open_tickets * 0.55 + new_unresolved)

            # Payment failures: credit cards fail more (expiry, limits).
            payfail_p = np.clip(0.012 + 0.035 * cc + 0.03 * (1 - health), 0, 0.4)
            payment_failed = (rng.random(n) < payfail_p).astype(int)

            # NPS survey roughly quarterly
            surveyed = (rng.random(n) < 0.3)
            nps = np.where(
                surveyed,
                np.clip(nps * 0.6 + (3.0 + 7.5 * health) * 0.4 + rng.normal(0, 0.8, n), 0, 10),
                nps,
            )

            # ---- rolling windows ----
            hist_logins.append(logins.astype(float))
            hist_tickets.append(n_tickets.astype(float))
            hist_payfail.append(payment_failed.astype(float))
            win = slice(max(0, t - 2), t + 1)
            tickets_90d = np.sum(hist_tickets[win], axis=0)
            payfail_90d = np.sum(hist_payfail[win], axis=0)

            if t >= 3:
                prior = np.mean(hist_logins[max(0, t - 4) : t - 1], axis=0) + 1e-6
                decline = np.clip(1.0 - (logins / prior), 0.0, 1.0)
            else:
                decline = np.zeros(n)

            tenure_years = (tenure0 + t) / 12.0
            adoption_low = 1.0 - (modules_used / self.n_modules)
            seat_util_low = 1.0 - np.clip(active_seats / np.maximum(seats, 1), 0, 1)
            onboarding_incomplete = np.clip(1.0 - onboarding, 0, 1) * (t < 6) * 1.0 + np.clip(
                1.0 - onboarding, 0, 1
            ) * 0.35
            price_recent = ((t - price_increase_month) <= 6).astype(float)
            detractor = (nps <= 6).astype(float)

            # ---- discrete-time hazard ----
            base_logit = np.log(
                self.sim["base_monthly_churn_hazard"] / (1 - self.sim["base_monthly_churn_hazard"])
            )
            scale = float(self.sim.get("hazard_scale", 1.0))
            drivers = (
                w["support_tickets_90d"] * tickets_90d
                + w["unresolved_tickets"] * open_tickets
                + w["login_frequency_decline"] * decline * 3.0
                + w["feature_adoption_low"] * adoption_low * 3.0
                + w["payment_failures_90d"] * payfail_90d * 1.6
                + w["nps_detractor"] * detractor
                + w["contract_month_to_month"] * m2m
                + w["tenure_protective"] * tenure_years
                + w["price_increase_recent"] * price_recent
                + w["onboarding_incomplete"] * onboarding_incomplete * 2.0
                + w["seats_utilisation_low"] * seat_util_low * 2.0
                + w["competitor_market_pressure"] * pressure
                + shock_w * np.where(shock_age >= 0, 1.0 - shock_mult, 0.0) * 3.0
            )
            logit = base_logit + scale * drivers
            hazard = _sigmoid(logit)
            # Annual/two-year contracts can realistically only cancel at renewal.
            renewal_window = np.ones(n, dtype=float)
            one_year = cust["contract_type"].to_numpy() == "One year"
            two_year = cust["contract_type"].to_numpy() == "Two year"
            renewal_window = np.where(one_year & (((tenure0 + t) % 12) != 0), 0.12, renewal_window)
            renewal_window = np.where(two_year & (((tenure0 + t) % 24) != 0), 0.05, renewal_window)
            hazard = hazard * renewal_window

            churned_now = active & (rng.random(n) < hazard)

            # ---- emit rows for active customers ----
            idx = np.where(active)[0]
            rows.append(
                pd.DataFrame(
                    {
                        "customer_id": cust["customer_id"].to_numpy()[idx],
                        "month": month,
                        "month_index": t,
                        "logins": logins[idx],
                        "session_minutes": session_minutes[idx],
                        "active_seats": active_seats[idx],
                        "licensed_seats": seats[idx],
                        "feature_modules_used": modules_used[idx],
                        "support_tickets": n_tickets[idx],
                        "unresolved_tickets": np.round(open_tickets[idx], 2),
                        "payment_failed": payment_failed[idx],
                        "nps_score": np.round(nps[idx], 1),
                        "mrr": mrr_now[idx],
                        "price_increased": bump[idx].astype(int),
                        "shock_age": shock_age[idx],
                        "churn_hazard_true": np.round(hazard[idx], 5),
                    }
                )
            )

            # ---- ticket-level detail ----
            tk_idx = idx[n_tickets[idx] > 0]
            if len(tk_idx):
                counts = n_tickets[tk_idx].astype(int)
                rep = np.repeat(tk_idx, counts)
                total = len(rep)
                tickets.append(
                    pd.DataFrame(
                        {
                            "ticket_id": [f"TKT-{t:02d}-{k:07d}" for k in range(total)],
                            "customer_id": cust["customer_id"].to_numpy()[rep],
                            "opened_at": month
                            + pd.to_timedelta(rng.integers(0, 28, size=total), unit="D"),
                            "category": rng.choice(TICKET_CATEGORIES, size=total),
                            "priority": rng.choice(
                                ["Low", "Medium", "High", "Urgent"], size=total,
                                p=[0.31, 0.39, 0.22, 0.08],
                            ),
                            "resolved": (rng.random(total) > 0.24).astype(int),
                            "first_response_hours": np.round(
                                rng.gamma(2.0, 3.5, size=total), 1
                            ),
                            "satisfaction_score": np.where(
                                rng.random(total) < 0.45,
                                np.round(rng.uniform(1, 5, size=total), 0),
                                np.nan,
                            ),
                        }
                    )
                )

            # ---- invoices ----
            invoices.append(
                pd.DataFrame(
                    {
                        "invoice_id": [f"INV-{t:02d}-{k:07d}" for k in range(len(idx))],
                        "customer_id": cust["customer_id"].to_numpy()[idx],
                        "invoice_date": month,
                        "amount": np.round(mrr_now[idx], 2),
                        "status": np.where(payment_failed[idx] == 1, "failed", "paid"),
                        "payment_method": cust["payment_method"].to_numpy()[idx],
                    }
                )
            )

            churn_month = np.where(churned_now, t, churn_month)
            active = active & ~churned_now

        panel = pd.concat(rows, ignore_index=True)
        tickets_df = (
            pd.concat(tickets, ignore_index=True) if tickets else pd.DataFrame()
        )
        invoices_df = pd.concat(invoices, ignore_index=True)
        self._tickets_df = tickets_df
        self._invoices_df = invoices_df
        return panel, churn_month, active

    # ------------------------------------------------------------------
    # 3. Assemble
    # ------------------------------------------------------------------
    def run(self) -> GeneratedData:
        banner(log, "STAGE 1 — Simulating subscription business")
        log.info(
            f"customers={self.n:,}  months={self.T}  "
            f"cutoff={self.cutoff_date.date()}  horizon={self.horizon}m"
        )

        cust = self._static_attributes()
        panel, churn_month, still_active = self._simulate_panel(cust)

        cust = cust.drop(columns=["_engagement", "_onboarding_score"])
        cust["churn_month_index"] = churn_month
        cust["churn_date"] = [
            self.month_starts[m] if m >= 0 else pd.NaT for m in churn_month
        ]
        cust["is_active_at_snapshot"] = still_active.astype(int)

        last_active = (
            panel.groupby("customer_id")["month"].max().rename("last_active_date")
        )
        cust = cust.merge(last_active, on="customer_id", how="left")
        cust["cohort_month"] = cust["signup_date"].dt.to_period("M").astype(str)

        # ---- point-in-time label -------------------------------------
        # Eligible = still a customer at the cutoff.
        churned_before_cutoff = (churn_month >= 0) & (churn_month < self.cutoff_idx)
        churned_in_horizon = (churn_month >= self.cutoff_idx)
        cust["eligible_for_modeling"] = (~churned_before_cutoff).astype(int)
        cust["churned"] = churned_in_horizon.astype(int)

        elig = cust["eligible_for_modeling"] == 1
        rate = cust.loc[elig, "churned"].mean()
        log.info(
            f"eligible at cutoff: {int(elig.sum()):,}  |  "
            f"churned in {self.horizon}-month horizon: {int(cust.loc[elig,'churned'].sum()):,}  "
            f"({rate:.2%})"
        )
        log.info(
            f"revenue in eligible book: ${cust.loc[elig,'monthly_recurring_revenue'].sum():,.0f} MRR"
        )

        return GeneratedData(
            customers=cust,
            monthly_usage=panel,
            support_tickets=self._tickets_df,
            invoices=self._invoices_df,
        )


# ==========================================================================
#  CLI entry point
# ==========================================================================
def generate_and_save(cfg: Config | None = None, seed: int | None = None) -> GeneratedData:
    """Run the simulator and persist the four raw tables."""
    cfg = cfg or get_config()
    data = SubscriptionSimulator(cfg, seed=seed).run()
    out: Path = cfg.data_raw
    save_table(data.customers, out / "customers.parquet")
    save_table(data.monthly_usage, out / "monthly_usage.parquet")
    save_table(data.support_tickets, out / "support_tickets.parquet")
    save_table(data.invoices, out / "invoices.parquet")
    log.info(f"raw tables written to {out}")
    for k, v in data.summary().items():
        log.info(f"  {k:24s} {v:>12,}")
    return data


if __name__ == "__main__":
    generate_and_save()
