#!/usr/bin/env python
"""
How good *could* a churn model be on this data?

Most churn write-ups report an AUC with no reference point, which makes the
number meaningless: 0.81 is excellent on one dataset and poor on another.
Because this data is simulated, we know each account's true monthly churn
hazard, so we can compute the ceiling directly and ask the question that
actually matters — **how much of the achievable signal did the model capture?**

Two reference points:

* **Clairvoyant oracle** — the true hazard *during* the prediction horizon.
  This is the genuine ceiling: it is the optimal score, and the gap between it
  and 1.0 is irreducible Bernoulli noise (a customer with a 20% hazard either
  leaves or doesn't; nothing predicts the coin flip).
* **Recent-hazard benchmark** — the true hazard in the 3 months *before* the
  cutoff. A strong reference point, but **not** an upper bound: collapsing
  hazard to a 3-month average throws away structure that genuinely predicts
  future hazard (contract renewal timing, tenure, where an account sits in a
  deterioration arc). A good model using 100 features can and does beat it —
  which is itself a useful result, not an anomaly.

    python scripts/benchmark_ceiling.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churntrack.config import get_config  # noqa: E402
from churntrack.utils.io import banner, get_logger, load_json, load_table, save_json  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

log = get_logger("churntrack.ceiling")


def main() -> None:
    cfg = get_config()
    banner(log, "Signal ceiling benchmark")

    cust = load_table(cfg.data_raw / "customers.parquet")
    usage = load_table(cfg.data_raw / "monthly_usage.parquet")
    T = int(cfg.simulation["observation_months"])
    cutoff = T - int(cfg.simulation["prediction_horizon_months"])

    elig = cust[cust.eligible_for_modeling == 1][["customer_id", "churned"]]

    future = (usage[usage.month_index >= cutoff]
              .groupby("customer_id")["churn_hazard_true"].mean().rename("hz_future"))
    past = (usage[(usage.month_index >= cutoff - 3) & (usage.month_index < cutoff)]
            .groupby("customer_id")["churn_hazard_true"].mean().rename("hz_past"))

    d = (elig.merge(future, on="customer_id", how="left")
             .merge(past, on="customer_id", how="left").fillna(0))
    y = d["churned"]

    clair_auc = roc_auc_score(y, d["hz_future"])
    clair_pr = average_precision_score(y, d["hz_future"])
    real_auc = roc_auc_score(y, d["hz_past"])
    real_pr = average_precision_score(y, d["hz_past"])

    try:
        m = load_json(cfg.reports_dir / "model_metrics.json")
        best = m["best_model"]
        model_auc = m["metrics"][best]["roc_auc"]
        model_pr = m["metrics"][best]["pr_auc"]
    except FileNotFoundError:
        log.warning("model metrics not found — run `python scripts/run_pipeline.py --only train` first")
        return

    base = float(y.mean())
    # Share of achievable signal, measured above the 0.5 chance floor and against
    # the CLAIRVOYANT oracle — the only true upper bound here.
    captured = (model_auc - 0.5) / (clair_auc - 0.5)
    vs_recent = (model_auc - 0.5) / (real_auc - 0.5)

    log.info(f"{'':34s} {'ROC-AUC':>9} {'PR-AUC':>9}")
    log.info(f"{'random baseline':34s} {0.5:>9.4f} {base:>9.4f}")
    log.info(f"{'ChurnTrack (' + best + ')':34s} {model_auc:>9.4f} {model_pr:>9.4f}")
    log.info(f"{'recent-hazard benchmark':34s} {real_auc:>9.4f} {real_pr:>9.4f}")
    log.info(f"{'clairvoyant oracle (CEILING)':34s} {clair_auc:>9.4f} {clair_pr:>9.4f}")
    log.info("")
    log.info(f"Share of achievable signal captured : {captured:.1%}  (vs the clairvoyant ceiling)")
    log.info(f"Versus the recent-hazard benchmark  : {vs_recent:.1%}")
    if vs_recent > 1.0:
        log.info(
            "  > The model beats the recent-hazard benchmark because a 3-month hazard "
            "average discards structure the model exploits — contract renewal timing, "
            "tenure, and position in a deterioration arc."
        )
    log.info(
        f"The remaining {1 - captured:.0%} gap to the ceiling is irreducible: a customer "
        "with a given hazard either churns or does not. No model closes it."
    )

    out = {
        "base_rate": base,
        "model": best,
        "model_roc_auc": model_auc,
        "model_pr_auc": model_pr,
        "recent_hazard_benchmark_roc_auc": float(real_auc),
        "recent_hazard_benchmark_pr_auc": float(real_pr),
        "clairvoyant_oracle_roc_auc": float(clair_auc),
        "clairvoyant_oracle_pr_auc": float(clair_pr),
        "share_of_achievable_signal_captured": float(captured),
        "ratio_vs_recent_hazard_benchmark": float(vs_recent),
        "note": (
            "The clairvoyant oracle is the true ceiling; the recent-hazard figure is a "
            "reference point, not a bound, and a strong model can exceed it. Both are "
            "computable only because the data is simulated and the latent hazard is "
            "known. On real data this benchmark does not exist — which is precisely why "
            "an unanchored AUC should be treated with suspicion."
        ),
    }
    save_json(out, cfg.reports_dir / "signal_ceiling.json")
    log.info(f"written to {cfg.reports_dir / 'signal_ceiling.json'}")


if __name__ == "__main__":
    main()
