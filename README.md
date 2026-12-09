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

> ### ⚠️ On the business numbers
> The data is **simulated** and every uplift figure is a **modelling assumption**, not a
> measured result. The project deliberately refuses to claim savings it cannot evidence.
> `GET /campaign/experiment-design` returns the holdout test that *would* turn those
> assumptions into evidence — and currently reports that the test is **underpowered** at a
> 20% MDE. That honesty is the point.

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

### How good *could* a model be here? (`make ceiling`)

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

It also *beats* the recent-hazard benchmark (112.7%) — not an anomaly. Collapsing hazard to
a 3-month average discards structure the model genuinely exploits: contract renewal timing,
tenure, and where an account sits in a deterioration arc.

### Business picture

- **11,145** live accounts · **$15.9M ARR**
- **$1.27M ARR at risk** (7.8% of book) over the next quarter
- The **top 3 risk deciles hold 71% of all ARR at risk but only 27% of total ARR** — this
  asymmetry is the entire commercial case for targeted retention
- A **$150K** campaign funds **1,984** accounts for a simulated **2.80× ROI**

---

## Quickstart

```bash
make setup
```

```bash
make pipeline
```

```bash
make app
```

`make setup` builds `.venv` and installs dependencies. `make pipeline` runs all seven
stages in **~60s** (measured on an Apple M4; SHAP attribution is 51s of it,
every other stage finishes in under 3s). `make app` opens the dashboard at <http://localhost:8501>;
`make api` serves FastAPI docs at <http://localhost:8000/docs>.

Everything runs on local parquet files — **PostgreSQL and Docker are optional**.

```bash
make help
```

---

## Architecture

```
  generate ──▶ features ──▶ segment ──▶ train ──▶ explain ──▶ score ──▶ recommend
     │            │            │          │          │          │          │
  4 raw        99 PIT        RFM +     LR / RF /   SHAP     calibrated  driver→play
  tables      features      K-Means     XGBoost   drivers      risk      + budget
     │                                     │                     │          │
     └── PostgreSQL (optional) ────────────┴──── FastAPI ─────────┴──── Streamlit
```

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

## Design decisions worth explaining

These are the choices an interviewer will probe. Each one was a real fork in the road.

### 1. Point-in-time correctness, enforced by a guard that fails loudly

Features are built **strictly before** a cutoff; the label is "cancelled in the 3 months
after it". Accounts that churned before the cutoff are excluded, exactly as they would be
in production. A `LEAKY_COLUMNS` guard raises a `RuntimeError` if ground-truth columns
ever reach the feature table, and a test asserts the guard itself fires
(`test_leakage_guard_actually_raises`). A silent guard is worse than none.

### 2. Churn is *caused*, not sampled

Rather than assigning labels randomly, the simulator runs a **discrete-time hazard model**:
each month an account's log-odds of cancelling is a weighted sum of observable behaviours.
Because the causal structure is real and known, SHAP recovers genuine signal and the
playbook maps to drivers that actually move the hazard.

Accounts also receive **deterioration shocks** — healthy for months, then a sharp decline.
Without them, survivorship makes the surviving book too homogeneous to separate (adding
them lifted PR-AUC from 0.15 to 0.30).

### 3. Risk bands are percentiles, not probability cutoffs

The obvious choice — Critical ≥ 0.70, High ≥ 0.50 — is wrong at an 8.55% base rate. A
*well-calibrated* model almost never emits P > 0.5, so that scheme put **7 customers** in
the "High" band. Retention teams work a ranked list, so bands are percentiles of the book
(top 2% / 10% / 25%), giving stable, actionable cohorts. The probability mode is still
available via `risk_band_method: probability`.

Percentile banding has one failure mode worth defending against. A random forest emits
many tied probabilities, and averaging trees in parallel makes run-to-run results differ
by ~1e-14. Rank the raw floats and that noise reshuffles the ties, flipping every account
sitting on a band boundary — measured at **622 of 11,145 accounts (5.6%) changing band
between two identical runs**. Ranking therefore rounds to 12 decimals and breaks ties on
`customer_id`, which drops it to zero. Band *counts* were never affected; which specific
account carried which label was.

### 4. Calibration, because revenue-at-risk is multiplication

Revenue at risk is `P(churn) × value`. A model with perfect *ranking* but distorted
*probabilities* destroys that arithmetic. Every model is wrapped in isotonic calibration
fitted on a held-out split, and a test asserts mean predicted probability tracks the actual
rate within 4 points.

This also explains why **XGBoost's `scale_pos_weight` is deliberately off**: re-weighting
the positive class and then calibrating distorts the probability surface twice. Measured
PR-AUC dropped from 0.267 to 0.238 with it on.

### 5. Performance curves use the held-out split only

The gain curve first drew from the full scored book — and shot to ~100% by the 30th
percentile, because the book contains training rows and a Random Forest ranks its own
training data almost perfectly. Training saves `test_predictions.parquet` and the dashboard
reads only that. The scored book is for *operating*; the test split is for *judging*.

### 6. Prioritise by value, never by probability

Sorting by `P(churn)` sends the team after a $29 account before a $600 one. Everything
ranks on `P(churn) × CLV`, where CLV is discounted and margin-adjusted.

### 7. The budget allocator refuses negative-ROI spend

Greedy knapsack on ROI, with a floor: a play returning less than it costs is never funded,
however risky the account. Tests assert the budget is never exceeded and that bigger
budgets never save less.

### 8. Chart colours are computed, not chosen

The dashboard runs a **pastel-pink → burgundy** palette, and every step in it is validated by
`scripts/validate_palette.py` (a Python port of a reference JS validator, since this toolchain
has no Node): OKLab ΔE under simulated protanopia/deuteranopia, lightness band, chroma floor,
and WCAG contrast. Re-check anytime with `make validate-palette`.

Two findings drove the chart designs:

- **Risk bands are an ordinal one-hue ramp**, not the four status colours — the status palette
  *fails* the categorical normal-vision floor (warning↔serious ΔE 12.1 < 15). Severity is
  ordered magnitude, so it takes a ramp: pale pink = Low, deep burgundy = Critical.
- **A single hue family supports exactly two categorical series.** Three same-hue steps fail the
  normal-vision floor (ΔE 13.6 < 15); four fail badly (10.2). So the model-comparison chart is
  drawn as **small multiples** — one panel per metric, single colour — instead of four grouped
  series in four indistinguishable shades. Facet when the palette runs out; never invent a
  fifth shade nobody can tell apart.

### 9. Interactivity is in controls, not in chart clicks

Every Plotly figure ships hover tooltips, a visible toolbar (zoom, box-zoom, reset, PNG export),
and unified crosshairs on the gain curve. Drill-downs run through **Streamlit widgets** —
a `segmented_control` on Overview, a `selectbox` + slider on Drivers — rather than click-to-select
on the marks. That is a measured decision, not a shortcut: Streamlit's `on_select="rerun"` returns
an empty selection for bar traces (verified against a minimal probe app, with every `dragmode`
and with box-select). Widgets work, are keyboard-accessible, and survive a Streamlit upgrade.

---

## The retention playbook

Each play declares the driver families it addresses and an MRR floor. A play is a candidate
when it addresses one of the account's top SHAP drivers and clears that floor. Candidates
are ranked by `value_saved = P(churn) × assumed_uplift × CLV` minus cost.

| Play | Cost | Assumed uplift | Addresses |
|---|---|---|---|
| Dunning + payment recovery | $15 | 45% | Payment failures |
| Priority support escalation | $60 | 25% | Unresolved tickets, support volume |
| CSM health check call | $85 | 22% | Usage decline, low adoption, unused seats |
| Re-onboarding sprint | $140 | 28% | Incomplete onboarding, low adoption |
| Executive business review | $220 | 30% | Detractors, unresolved issues (MRR ≥ $199) |
| Annual contract migration | 12% of ARR | 35% | Month-to-month, recent price increase |
| Service credit | 8% of ARR | 18% | Price increase, negative sentiment |

At a $150K budget the allocator favours **dunning recovery (6.4× ROI)** — cheap, mechanical,
and highly effective — over executive outreach, which is expensive and reaches few accounts.
All uplift figures are assumptions; see the disclaimer above.

---

## API

```bash
make api
```

| Endpoint | Purpose |
|---|---|
| `GET /health` · `GET /model/info` | Liveness, metrics, feature count |
| `POST /predict` | Score by `customer_id` **or** a partial feature map (missing values filled from training medians) |
| `POST /predict/batch` | Batch scoring |
| `GET /customers/high-risk` | Ranked by value at risk; filter by band and MRR |
| `GET /customers/{id}` | Risk + **why** + recommended play, in one payload |
| `GET /portfolio/summary` | Revenue at risk by band |
| `GET /drivers/global` | Churn drivers across the book |
| `GET /campaign/optimize?budget=` | Re-run allocation at any budget |
| `GET /campaign/experiment-design` | Sample size to validate the uplift for real |

Every money-bearing response carries a `disclaimer` field. A test asserts it.

---

## Dashboard

```bash
make app
```

- **Overview** — ARR at risk, concentration by decile, segments ranked by value at risk
- **Accounts** — filterable ranked book, drill into any account's drivers and play
- **Drivers** — SHAP driver families and which one leads most often
- **Retention planner** — budget slider, live re-allocation, experiment design, CSV export
- **Model** — model comparison, gain curve (held-out split only)

---

## Project layout

```
ChurnTrack/
├── config/config.yaml          # single source of truth for every stage
├── src/churntrack/
│   ├── data/      generate.py  db.py
│   ├── features/  build.py     segmentation.py
│   ├── models/    train.py     explain.py     predict.py
│   ├── retention/ recommend.py impact.py
│   └── utils/     io.py
├── api/main.py                 # FastAPI
├── app/streamlit_app.py        # dashboard (+ theme.py: validated palette)
├── sql/                        # schema + point-in-time feature views
├── scripts/                    # pipeline, ceiling benchmark, palette validator
├── notebooks/                  # exploratory analysis
├── tests/                      # 42 tests
└── docker/ + docker-compose.yml
```

Change `config/config.yaml`, re-run `make pipeline`, and the whole system updates
consistently — simulation size, hazard weights, model hyperparameters, risk bands,
CLV assumptions and the retention playbook are all declared there.

---

## Optional: PostgreSQL

```bash
cp .env.example .env
```

```bash
make postgres
```

`sql/01_schema.sql` creates the four raw tables; `sql/02_feature_views.sql` expresses the
same point-in-time feature logic in SQL, bounded by `:cutoff` so no future information can
leak. Without `DATABASE_URL` the pipeline uses parquet and logs that it skipped the step.

## Optional: Docker

```bash
docker compose up --build
```

Brings up Postgres, the API (`:8000`) and the dashboard (`:8501`). Images build the
artefacts at build time so containers start ready to serve.

> **Not verified on this machine** — Docker was not installed in the environment where this
> was built. The compose file and both Dockerfiles are syntactically valid and follow the
> standard pattern, but the image build has not been executed.

---

## Testing

```bash
make test
```

42 tests. The ones that matter most:

- **Leakage** — no ground-truth column survives; the guard itself is tested
- **Point-in-time** — churned accounts stop generating usage; labels only fall inside the horizon
- **Calibration** — mean predicted probability tracks the actual rate
- **Economics** — budget never exceeded, only positive-ROI plays funded, one play per customer
- **Play matching** — a recommended play always addresses a driver the account actually has
- **API** — bigger budget never saves less; disclaimer always present
- **Reproducibility** — risk bands survive row reordering and 1e-14 probability
  noise, so two runs of the pipeline label every account identically

```bash
make lint
```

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
6. **Docker images unbuilt** (see above).

---

## Tech stack

Python 3.11 · pandas · NumPy · scikit-learn · XGBoost · SHAP · SQLAlchemy · PostgreSQL ·
FastAPI · Streamlit · Plotly · pytest · ruff · Docker
