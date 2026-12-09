# Design decisions

These are the choices an interviewer will probe. Each one was a real fork in the road,
and most of them were taken after measuring the alternative.

For what the project is and how to run it, see the [README](../README.md).

---

## 1. Point-in-time correctness, enforced by a guard that fails loudly

Features are built **strictly before** a cutoff; the label is "cancelled in the 3 months
after it". Accounts that churned before the cutoff are excluded, exactly as they would be
in production. A `LEAKY_COLUMNS` guard raises a `RuntimeError` if ground-truth columns
ever reach the feature table, and a test asserts the guard itself fires
(`test_leakage_guard_actually_raises`). A silent guard is worse than none.

## 2. Churn is *caused*, not sampled

Rather than assigning labels randomly, the simulator runs a **discrete-time hazard model**:
each month an account's log-odds of cancelling is a weighted sum of observable behaviours.
Because the causal structure is real and known, SHAP recovers genuine signal and the
playbook maps to drivers that actually move the hazard.

Accounts also receive **deterioration shocks** — healthy for months, then a sharp decline.
Without them, survivorship makes the surviving book too homogeneous to separate (adding
them lifted PR-AUC from 0.15 to 0.30).

## 3. Risk bands are percentiles, not probability cutoffs

The obvious choice — Critical ≥ 0.70, High ≥ 0.50 — is wrong at an 8.55% base rate. A
*well-calibrated* model almost never emits P > 0.5, so that scheme put **7 customers** in
the "High" band. Retention teams work a ranked list, so bands are percentiles of the book
(top 2% / 10% / 25%), giving stable, actionable cohorts. The probability mode is still
available via `risk_band_method: probability`.

It has one failure mode. A forest emits many tied probabilities and its parallel tree
averaging shifts results by ~1e-14 between runs, which reshuffles those ties and flips
every account on a band boundary — **622 of 11,145 (5.6%) changed band between two
identical runs**. Ranking now rounds to 12 decimals and breaks ties on `customer_id`,
which drops it to zero.

## 4. Calibration, because revenue-at-risk is multiplication

Revenue at risk is `P(churn) × value`. A model with perfect *ranking* but distorted
*probabilities* destroys that arithmetic. Every model is wrapped in isotonic calibration
fitted on a held-out split, and a test asserts mean predicted probability tracks the actual
rate within 4 points.

This also explains why **XGBoost's `scale_pos_weight` is deliberately off**: re-weighting
the positive class and then calibrating distorts the probability surface twice. Measured
PR-AUC dropped from 0.267 to 0.238 with it on.

## 5. Performance curves use the held-out split only

The gain curve first drew from the full scored book — and shot to ~100% by the 30th
percentile, because the book contains training rows and a Random Forest ranks its own
training data almost perfectly. Training saves `test_predictions.parquet` and the dashboard
reads only that. The scored book is for *operating*; the test split is for *judging*.

## 6. Spend follows value, and never goes negative

Sorting by `P(churn)` sends the team after a $29 account before a $600 one, so everything
ranks on `P(churn) × CLV` with CLV discounted and margin-adjusted. Allocation is a greedy
knapsack on ROI with a floor — a play returning less than it costs is never funded, however
risky the account. Tests assert the budget is never exceeded and that bigger budgets never
save less.
