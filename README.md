# ChurnTrack

**End-to-end customer churn prediction and retention recommendation system.**

Most churn projects stop at a probability. A probability is not a decision. ChurnTrack
answers the five questions a retention team actually has to resolve before spending money:

| Question | Where it's answered |
|---|---|
| Which customers are likely to leave? | Calibrated risk model + ranked book |
| **Why** are they leaving? | Per-customer SHAP attributions, grouped into actionable driver families |
| Which customers should we prioritise? | `P(churn) × CLV` — not probability, which sends you after cheap accounts |
| How much revenue is at risk? | Discounted, margin-adjusted value at risk by band, segment and decile |
| Which retention strategies should we test? | Driver→play matching, budget-constrained allocation, and the experiment that would validate it |

> **⚠️ On the business numbers.** The data is **simulated** and every uplift figure is a
> **modelling assumption**, not a measured result. `GET /campaign/experiment-design` returns
> the holdout test that *would* turn those assumptions into evidence — and reports that it is
> currently **underpowered** at a 20% MDE. That honesty is the point.

---

## Results

Held-out test split, 2,229 accounts the model never saw in training.

| Model | ROC-AUC | PR-AUC | Brier | Lift @10% | Recall @10% |
|---|---|---|---|---|---|
| Logistic Regression | 0.7727 | 0.2530 | 0.0697 | 4.15× | 41.4% |
| **Random Forest** ← selected | **0.8125** | **0.2754** | **0.0691** | **4.21×** | **41.9%** |
| XGBoost | 0.7980 | 0.2668 | 0.0689 | 4.21× | 41.9% |

Base rate is **8.55%**, so PR-AUC of 0.275 is **3.2× the base rate** — and ROC-AUC flatters
every model at this imbalance, which is why selection is on PR-AUC.

### How good *could* a model be here? (`scripts/benchmark_ceiling.py`)

An AUC with no reference point is meaningless. Because the data is simulated, the true
latent hazard is known, so the ceiling is computable:

| | ROC-AUC | PR-AUC |
|---|---|---|
| Random baseline | 0.5000 | 0.0855 |
| **ChurnTrack (Random Forest)** | **0.8125** | **0.2754** |
| Recent-hazard benchmark | 0.7774 | 0.2967 |
| Clairvoyant oracle (true ceiling) | 0.8598 | 0.4631 |

**The model captures 86.9% of the achievable signal.** The remaining 13% is irreducible:
an account with a 20% hazard either leaves or doesn't, and nothing predicts that coin flip.
It beats the recent-hazard benchmark because collapsing hazard to a 3-month average discards
structure the model exploits — renewal timing, tenure, position in a deterioration arc.

### Business picture

- **11,145** live accounts · **$15.9M ARR**
- **$1.27M ARR at risk** (7.8% of book) over the next quarter
- The **top 3 risk deciles hold 71% of all ARR at risk but only 27% of total ARR** — this
  asymmetry is the entire commercial case for targeted retention
- A **$150K** campaign funds **1,984** accounts for a simulated **2.80× ROI**

---

## Quickstart

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt   # installs churntrack itself too
.venv/bin/python scripts/run_pipeline.py    # all seven stages, ~60s on an M4
.venv/bin/streamlit run app/streamlit_app.py
```

The dashboard opens at <http://localhost:8501>. `uvicorn api.main:app --reload` serves the
FastAPI docs at <http://localhost:8000/docs>. Individual stages run with
`scripts/run_pipeline.py --only train` (or `--from score` to resume).

Everything runs on local parquet — **PostgreSQL and Docker are optional**.

---

## Architecture

| Stage | Module | Output |
|---|---|---|
| 1. Simulate | `data/generate.py` | `customers`, `monthly_usage`, `support_tickets`, `invoices` |
| 2. Features | `features/build.py` | 99 point-in-time features + leakage guard |
| 3. Segment | `features/segmentation.py` | RFM segments + behavioural clusters |
| 4. Train | `models/train.py` | 3 calibrated models + held-out predictions |
| 5. Explain | `models/explain.py` | Global + per-customer SHAP, mapped to driver families |
| 6. Score | `models/predict.py` | Risk probability + percentile band for every account |
| 7. Recommend | `retention/recommend.py` | Matched play, expected value, funded target list |

---

## Design decisions

Six choices that an interviewer will probe — point-in-time correctness, causal churn
generation, percentile risk bands, probability calibration, honest performance curves,
and value-weighted budget allocation — are written up in **[docs/DESIGN.md](docs/DESIGN.md)**,
with the measurements behind each one.

---

## The retention playbook

A play is a candidate when it addresses one of the account's top SHAP drivers and clears
its MRR floor. Candidates rank by `value_saved = P(churn) × assumed_uplift × CLV` minus cost.

| Play | Cost | Assumed uplift | Addresses |
|---|---|---|---|
| Dunning + payment recovery | $15 | 45% | Payment failures |
| Priority support escalation | $60 | 25% | Unresolved tickets, support volume |
| CSM health check call | $85 | 22% | Usage decline, low adoption, unused seats |
| Re-onboarding sprint | $140 | 28% | Incomplete onboarding, low adoption |
| Executive business review | $220 | 30% | Detractors, unresolved issues (MRR ≥ $199) |
| Annual contract migration | 12% of ARR | 35% | Month-to-month, recent price increase |
| Service credit | 8% of ARR | 18% | Price increase, negative sentiment |

At $150K the allocator favours **dunning recovery (6.4× ROI)** over executive outreach.
All uplift figures are assumptions; see the disclaimer above.

---

## API

```bash
.venv/bin/uvicorn api.main:app --reload   # docs at localhost:8000/docs
```

Eleven endpoints. The ones that carry the argument:

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score by `customer_id` **or** a partial feature map |
| `GET /customers/{id}` | Risk + **why** + recommended play, in one payload |
| `GET /campaign/optimize?budget=` | Re-run the allocation at any budget |
| `GET /campaign/experiment-design` | Sample size to validate the uplift for real |

Every money-bearing response carries a `disclaimer` field. A test asserts it.

---

## Dashboard

```bash
.venv/bin/streamlit run app/streamlit_app.py   # localhost:8501
```

Five pages: **Overview** (ARR at risk, concentration by decile), **Accounts** (filterable
ranked book, drill into any account's drivers and play), **Drivers** (SHAP families),
**Retention planner** (budget slider, live re-allocation, experiment design, CSV export)
and **Model** (comparison, gain curve on the held-out split only).

---

## Configuration

Simulation size, hazard weights, hyperparameters, risk bands, CLV assumptions and the
retention playbook are all declared in `config/config.yaml`. Change it, re-run
the pipeline, and the whole system updates consistently.

---

## Optional: PostgreSQL and Docker

```bash
cp .env.example .env
.venv/bin/python scripts/run_pipeline.py --with-postgres   # also load the SQL tables
docker compose up --build                                  # Postgres + API + dashboard
```

`sql/02_feature_views.sql` expresses the same point-in-time logic in SQL, bounded by
`:cutoff` so no future information can leak. Without `DATABASE_URL` the pipeline uses
parquet and logs that it skipped the step.

> **Docker not verified** — it was not installed where this was built. The compose file
> and both Dockerfiles are valid and follow the standard pattern, but unbuilt.

---

## Testing

```bash
.venv/bin/pytest      # 42 tests
.venv/bin/ruff check .
```

The ones that matter most: **leakage** (no ground-truth column survives, and the guard
itself is tested), **calibration** (mean predicted probability tracks the actual rate),
**economics** (budget never exceeded, only positive-ROI plays funded) and
**reproducibility** (two runs label every account identically).

---

## Known limitations

1. **The data is simulated.** Real churn is messier, and real feature pipelines fight
   missingness and late-arriving data that this project does not model.
2. **Uplift rates are assumptions.** Nothing here measures a causal effect. The
   experiment-design endpoint exists precisely because that gap is real.
3. **The validating experiment is currently underpowered** — 1,358 accounts needed at a 20%
   MDE, 1,115 available. Either accept a larger MDE, widen eligibility, or run across two
   horizons.
4. **Contract type dominates SHAP (41%)**, partly a structural artefact of renewal windows.
   It is also largely immutable mid-term, which is why the playbook routes it to a
   contract-migration offer rather than a CSM call.
5. **No drift monitoring.** A production deployment needs feature-drift and
   calibration-drift alerting, and scheduled retraining.
6. **Docker images unbuilt** — the compose file and Dockerfiles are valid but were never built.

---

## Tech stack

Python 3.11 · pandas · NumPy · scikit-learn · XGBoost · SHAP · SQLAlchemy · PostgreSQL ·
FastAPI · Streamlit · Plotly · pytest · ruff · Docker
