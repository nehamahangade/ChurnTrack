# ChurnTrack

**End-to-end customer churn prediction and retention recommendation system.**

**[Live dashboard →](https://churntracking.streamlit.app)**

Most churn projects stop at a probability. A probability is not a decision. ChurnTrack
answers the five questions a retention team actually has to resolve before spending money:

| Question | Where it's answered |
|---|---|
| Which customers are likely to leave? | Calibrated risk model + ranked book |
| **Why** are they leaving? | Per-customer SHAP attributions, grouped into actionable driver families |
| Which customers should we prioritise? | `P(churn) × CLV` — not probability, which sends you after cheap accounts |
| How much revenue is at risk? | Discounted, margin-adjusted value at risk by band, segment and decile |
| Which retention strategies should we test? | Driver→play matching, budget-constrained allocation, and the experiment that would validate it |

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · SQLAlchemy · PostgreSQL · FastAPI · Streamlit · Plotly · Docker

> **⚠️ On the business numbers.** The data is **simulated** and every uplift figure is a
> **modelling assumption**, not a measured result. The retention planner reports the holdout
> test that *would* turn those assumptions into evidence — and reports that it is currently
> **underpowered** at a 20% minimum detectable effect. That honesty is the point.

---

## Overview

The project connects four capabilities, and a ranked list of risk scores delivers only the first:

- **Predict**: estimate each account's probability of cancelling within the next three months, calibrated so the number means what it says.
- **Explain**: attribute each prediction to the behaviours that drove it, grouped into driver families a team can act on.
- **Prioritise**: rank by expected revenue at risk rather than by probability, so effort follows value.
- **Allocate**: match each account to a retention play and fund the plays a fixed budget can afford, refusing any spend that returns less than it costs.

A shared scoring service keeps preprocessing, calibration and banding consistent across the dashboard, the prediction service and the budget allocator.

## Application Features

| Workspace | What it provides |
|---|---|
| Overview | Portfolio revenue at risk, concentration by risk decile, segments ranked by value at risk |
| Accounts | Filterable ranked book with per-account drivers and the recommended play |
| Drivers | Global SHAP driver families and how often each one leads |
| Retention planner | Budget allocation, expected value saved, and the experiment that would validate it |
| Model | Model comparison and a gain curve drawn from the held-out split only |

Views include filters for risk band, segment and monthly revenue. Plotly charts support hover inspection and image export, and the funded target list exports to CSV.

## Dataset

The simulator generates a 24-month subscription business of 20,000 customers across four tables.

| Table | Rows | Contents |
|---|---|---|
| customers | 20,000 | Plan, contract type, region, industry, support tier, tenure, pricing |
| monthly_usage | 362,604 | Logins, sessions, feature adoption, seat utilisation per account-month |
| support_tickets | 574,677 | Volume, severity, resolution state, sentiment |
| invoices | 362,604 | Billing events, payment failures, discounts |

Churn is not sampled. Each month an account's log-odds of cancelling is a weighted sum of its observable behaviours, evaluated as a discrete-time hazard model. Accounts also receive deterioration shocks: healthy for months, then a sharp decline after a trigger event. Because the causal structure is defined rather than random, SHAP recovers genuine signal and the retention playbook maps to drivers that actually move the hazard.

The data contains no real customer records and does not establish how these models would perform on a real subscription business.

## Machine Learning Approach

### Point-in-Time Correctness

Features are built strictly before a cutoff date. The label is whether the account cancelled in the three months after it. Accounts that had already churned before the cutoff are excluded, exactly as they would be in production.

Training and inference use the same 99 features, drawn from twelve behavioural modules covering engagement trend, support burden, billing health, adoption depth, contract position and tenure.

### Preventing Target Leakage

Some columns in the generated data already contain the outcome. Including them would produce misleadingly strong results.

The feature builder excludes:

- The churn flag, churn date and churn reason
- The latent monthly hazard the simulator used to decide the outcome
- Deterioration shock state and shock age
- Any activity recorded after the feature cutoff

A `LEAKY_COLUMNS` guard raises a `RuntimeError` if any of these reach the feature table, and a regression test asserts the guard itself fires. A guard that fails silently is worse than no guard.

### Training and Evaluation

The 11,145 eligible accounts are split into disjoint groups. Preprocessing and calibration are fitted on training rows only, and model selection uses PR-AUC rather than ROC-AUC, which flatters every model at an 8.55% base rate.

Every model is wrapped in isotonic calibration fitted on a held-out split. This matters because revenue at risk is a multiplication: a model with perfect ranking but distorted probabilities destroys that arithmetic. A test asserts that mean predicted probability tracks the observed rate.

### Measured Model Performance

Results below were measured on 2,229 held-out accounts the models never saw in training.

| Model | ROC-AUC | PR-AUC | Brier | Lift @10% | Recall @10% |
|---|---|---|---|---|---|
| Logistic Regression | 0.7727 | 0.2530 | 0.0697 | 4.15× | 41.4% |
| Random Forest (selected) | 0.8125 | 0.2754 | 0.0691 | 4.21× | 41.9% |
| XGBoost | 0.7980 | 0.2668 | 0.0689 | 4.21× | 41.9% |

At an 8.55% base rate, a PR-AUC of 0.275 is 3.2× the base rate. Lift @10% describes how much of the churn the riskiest tenth of the book captures relative to contacting a random tenth.

### How Much Signal Is Available

An AUC with no reference point is meaningless. Because the data is simulated, the latent hazard that produced each outcome is known, so the ceiling is computable.

| | ROC-AUC | PR-AUC |
|---|---|---|
| Random baseline | 0.5000 | 0.0855 |
| ChurnTrack (Random Forest) | 0.8125 | 0.2754 |
| Recent-hazard benchmark | 0.7774 | 0.2967 |
| Clairvoyant oracle (true ceiling) | 0.8598 | 0.4631 |

The model captures 86.9% of the achievable signal. The remaining share is irreducible: an account carrying a 20% hazard either leaves or does not, and nothing predicts that outcome. The model exceeds the recent-hazard benchmark because collapsing hazard to a three-month average discards structure the model exploits, including renewal timing, tenure and position in a deterioration arc.

These results measure performance within the simulated dataset. They do not establish prospective accuracy on a real customer book.

## Risk Bands

Predicted probabilities are grouped by position in the ranked book rather than by absolute cutoffs.

| Band | Position | Accounts |
|---|---|---|
| Critical | Top 2% | 223 |
| High | Top 10% | 892 |
| Medium | Top 25% | 1,672 |
| Low | Remainder | 8,358 |

Absolute cutoffs fail here. A well-calibrated model at an 8.55% base rate almost never emits a probability above 0.5, so a scheme of Critical ≥ 0.70 and High ≥ 0.50 placed seven accounts in the High band. Retention teams work a ranked list, so bands are percentiles of the book.

Ranking rounds probabilities to twelve decimals and breaks ties on account identifier. Without this, floating-point variation of around 1e-14 between runs reshuffled tied probabilities and moved 622 of 11,145 accounts across band boundaries between two otherwise identical runs.

## Retention Playbook

Each play declares the driver families it addresses and a monthly revenue floor. A play is a candidate when it addresses one of the account's leading drivers and clears that floor. Candidates are ranked by expected value saved, calculated as predicted churn probability multiplied by the play's assumed uplift and the account's lifetime value, minus the cost of running it.

| Play | Cost | Assumed uplift | Addresses |
|---|---|---|---|
| Dunning and payment recovery | $15 | 45% | Payment failures |
| Priority support escalation | $60 | 25% | Unresolved tickets, support volume |
| CSM health check call | $85 | 22% | Usage decline, low adoption, unused seats |
| Re-onboarding sprint | $140 | 28% | Incomplete onboarding, low adoption |
| Executive business review | $220 | 30% | Detractors, unresolved issues |
| Annual contract migration | 12% of ARR | 35% | Month-to-month, recent price increase |
| Service credit | 8% of ARR | 18% | Price increase, negative sentiment |

Allocation is a greedy knapsack on return, with a floor: a play returning less than it costs is never funded, however risky the account. Tests assert that the budget is never exceeded and that a larger budget never saves less.

The uplift percentages are assumptions supplied to the model. They are not measured causal effects, and no part of this project establishes that any play produces the effect attributed to it.

## Turning Assumptions Into Evidence

The planner reports the randomised holdout test that would validate the assumed uplift: accounts required per arm, available population, and whether the test is feasible at a given minimum detectable effect.

At a 20% minimum detectable relative reduction in churn, the test requires 679 accounts per arm, so 1,358 in total, against 1,115 eligible high-risk accounts. The design is therefore underpowered as configured, and the planner reports that rather than concealing it. Accepting a larger detectable effect, widening eligibility or running across two churn horizons would each close the gap.

## Shared Scoring Architecture

```
Simulated subscription data
           |
           v
Point-in-time feature build with leakage guard
           |
           v
RFM and behavioural segmentation
           |
           v
Three calibrated candidate models
           |
           v
PR-AUC based selection
           |
           v
SHAP attribution mapped to driver families
           |
           v
Saved pipeline, held-out predictions, evaluation metadata
           |
           +-------------------+-------------------+
           |                   |                   |
           v                   v                   v
     Streamlit app      FastAPI service     Budget allocator
```

The fitted preprocessing and calibration remain attached to the model during inference. Identical inputs produce identical predictions from the same loaded artefact. Missing artefacts produce explicit errors rather than substitute estimates.

Performance curves are drawn only from the held-out split. An earlier version drew the gain curve from the full scored book and reached nearly complete capture by the thirtieth percentile, because the scored book contains training rows and a random forest ranks its own training data almost perfectly. The scored book is for operating; the test split is for judging.

## Technology Stack

| Layer | Technologies |
|---|---|
| Data processing | Python 3.11, pandas, NumPy |
| Storage | Parquet, PostgreSQL, SQLAlchemy |
| Machine learning | scikit-learn, XGBoost |
| Explainability | SHAP |
| Interactive analytics | Streamlit, Plotly |
| Prediction service | FastAPI, Pydantic, Uvicorn |
| Testing and code quality | pytest, ruff |
| Containers | Docker, Docker Compose |

## Testing and Validation

Validation completed with 42 passing tests.

Regression tests cover:

- Exclusion of target-derived predictors, and that the leakage guard raises
- Point-in-time correctness, including that churned accounts stop generating activity
- Calibration, with mean predicted probability tracking the observed rate
- Budget constraints, positive-return filtering, and one play per account
- Play matching, so a recommended play always addresses a driver the account has
- Monotonicity, so a larger budget never saves less
- Reproducibility, so two runs label every account identically

Docker images are defined but were never built, as Docker was not installed in the environment where this project was developed. The compose file and both Dockerfiles follow the standard pattern but remain unverified.

## Repository Structure

```
ChurnTrack/
├── api/                 FastAPI prediction service
├── app/                 Streamlit analytics application
├── artifacts/           Trained models, SHAP output, evaluation reports
├── config/              Single configuration file for every stage
├── data/
│   ├── raw/             Generated subscription tables
│   └── processed/       Features, scored book, held-out predictions
├── docker/              Container definitions
├── docs/                Design decisions
├── notebooks/           Exploratory analysis
├── scripts/             Pipeline runner, ceiling benchmark, palette validator
├── sql/                 Schema and point-in-time feature views
├── src/churntrack/
│   ├── data/            Simulation and database access
│   ├── features/        Feature build and segmentation
│   ├── models/          Training, explanation, scoring
│   ├── retention/       Play matching, allocation, impact
│   └── utils/           Shared IO
└── tests/               Modelling, retention and API regressions
```

Simulation size, hazard weights, model hyperparameters, risk band percentiles, lifetime value assumptions and the retention playbook are all declared in `config/config.yaml`. Changing it and re-running the pipeline updates the whole system consistently.

## Limitations

This project has not undergone external, prospective or commercial validation.

The simulator defines the relationships the models learn. A random account split does not assess performance across future time periods or different subscription businesses.

The project does not establish:

- That any retention play produces the uplift attributed to it
- Calibrated prediction uncertainty
- Fairness across real customer populations
- Financial impact or return on retention spending
- Production security or operational reliability

Contract type accounts for 41% of total SHAP attribution, partly a structural artefact of how renewal windows enter the hazard. It is also largely immutable mid-term, which is why the playbook routes it to a contract migration offer rather than a success call.

There is no drift monitoring. A production deployment would require feature-drift and calibration-drift alerting, scheduled retraining, verified prediction-time data, temporal and external evaluation, and a validated holdout experiment before any uplift claim.

## Project Documentation

[Design Decisions](docs/DESIGN.md)
