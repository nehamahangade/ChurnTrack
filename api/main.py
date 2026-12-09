"""
ChurnTrack FastAPI service.

Serves the model and, more importantly, the *decisions* around it: risk,
reasons, recommended play, and the budget-constrained target list.

Design notes
------------
* Artefacts are loaded once at startup into a module-level ``State``. Loading
  a joblib pipeline per request would dominate latency.
* ``/predict`` accepts either a ``customer_id`` (looked up in the scored book)
  or a partial feature payload — missing features are filled from training-set
  medians/modes, so a caller does not have to supply all 101 columns.
* Every money figure is returned alongside a disclaimer field. The API should
  make it hard to accidentally present simulated impact as real.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churntrack.config import get_config  # noqa: E402
from churntrack.models.predict import load_model  # noqa: E402
from churntrack.retention.impact import (  # noqa: E402
    DISCLAIMER,
    add_value_at_risk,
    experiment_design,
    portfolio_summary,
)
from churntrack.retention.recommend import RetentionRecommender  # noqa: E402
from churntrack.utils.io import get_logger, load_table  # noqa: E402

log = get_logger("churntrack.api")


# ==========================================================================
#  Application state
# ==========================================================================
class State:
    """Artefacts loaded once at startup."""

    ready: bool = False
    error: str | None = None
    cfg = None
    bundle: dict | None = None
    model = None
    feature_cols: list[str] = []
    features: pd.DataFrame | None = None
    scored: pd.DataFrame | None = None
    drivers: pd.DataFrame | None = None
    recommendations: pd.DataFrame | None = None
    global_importance: pd.DataFrame | None = None
    defaults: dict[str, Any] = {}
    recommender: RetentionRecommender | None = None


state = State()


def _load_artifacts() -> None:
    cfg = get_config()
    state.cfg = cfg
    bundle = load_model(cfg)
    state.bundle = bundle
    state.model = bundle["model"]
    state.feature_cols = bundle["feature_cols"]

    state.features = load_table(cfg.data_processed / "features_segmented.parquet")
    scored = load_table(cfg.data_processed / "scored_customers.parquet")
    state.scored = add_value_at_risk(scored, cfg)
    state.drivers = load_table(cfg.data_processed / "customer_drivers.parquet")

    try:
        state.recommendations = load_table(
            cfg.data_processed / "retention_recommendations.parquet"
        )
    except FileNotFoundError:
        state.recommendations = None
    try:
        state.global_importance = load_table(
            cfg.reports_dir / "shap_driver_families.parquet"
        )
    except FileNotFoundError:
        state.global_importance = None

    # Defaults for partial payloads
    f = state.features
    defaults: dict[str, Any] = {}
    for col in state.feature_cols:
        if col not in f.columns:
            continue
        s = f[col]
        defaults[col] = (
            float(s.median()) if pd.api.types.is_numeric_dtype(s)
            else (s.mode().iloc[0] if not s.mode().empty else "")
        )
    state.defaults = defaults
    state.recommender = RetentionRecommender(cfg)
    state.ready = True
    log.info(f"artefacts loaded — model '{bundle['name']}', {len(state.scored):,} customers")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _load_artifacts()
    except Exception as exc:  # pragma: no cover
        state.ready = False
        state.error = str(exc)
        log.error(f"startup failed: {exc}. Run `python scripts/run_pipeline.py` to build artefacts.")
    yield


app = FastAPI(
    title="ChurnTrack API",
    version="0.1.0",
    description=(
        "Churn prediction, SHAP-based explanation, and retention recommendations. "
        "⚠️ All monetary impact figures are SIMULATED modelling assumptions."
    ),
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def _require_ready() -> None:
    if not state.ready:
        raise HTTPException(
            status_code=503,
            detail=f"Artefacts not loaded ({state.error}). Run `python scripts/run_pipeline.py` first.",
        )


# ==========================================================================
#  Schemas
# ==========================================================================
class PredictRequest(BaseModel):
    customer_id: str | None = Field(None, description="Score an existing customer by id")
    features: dict[str, Any] | None = Field(
        None, description="Partial feature map; missing values filled from training medians"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"customer_id": "CUST-000123"},
                {"features": {"is_month_to_month": 1, "login_decline_3m": 0.8,
                              "support_tickets_3m": 6, "mrr": 79.0, "tenure_months": 9}},
            ]
        }
    }


class PredictResponse(BaseModel):
    customer_id: str | None
    churn_probability: float
    risk_band: str
    model: str
    disclaimer: str = DISCLAIMER


class BatchPredictRequest(BaseModel):
    customers: list[dict[str, Any]]


# ==========================================================================
#  Endpoints
# ==========================================================================
@app.get("/health", tags=["ops"])
def health() -> dict:
    return {
        "status": "ok" if state.ready else "degraded",
        "artefacts_loaded": state.ready,
        "error": state.error,
    }


@app.get("/model/info", tags=["model"])
def model_info() -> dict:
    _require_ready()
    b = state.bundle
    return {
        "name": b["name"],
        "threshold": b["threshold"],
        "metrics": b["metrics"],
        "n_features": len(state.feature_cols),
        "customers_scored": int(len(state.scored)),
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict", response_model=PredictResponse, tags=["model"])
def predict(req: PredictRequest) -> PredictResponse:
    _require_ready()
    if req.customer_id:
        row = state.scored[state.scored.customer_id == req.customer_id]
        if row.empty:
            raise HTTPException(404, f"Unknown customer_id: {req.customer_id}")
        r = row.iloc[0]
        return PredictResponse(
            customer_id=req.customer_id,
            churn_probability=float(r["churn_probability"]),
            risk_band=str(r["risk_band"]),
            model=str(state.bundle["name"]),
        )

    if not req.features:
        raise HTTPException(400, "Provide either customer_id or features")

    payload = dict(state.defaults)
    payload.update({k: v for k, v in req.features.items() if k in state.defaults})
    X = pd.DataFrame([payload])[state.feature_cols]
    p = float(state.model.predict_proba(X)[:, 1][0])
    # Single-row scoring cannot use percentile banding; fall back to cutoffs.
    bands = state.cfg.retention["risk_bands"]
    band = "Low"
    for name, spec in sorted(bands.items(), key=lambda kv: -kv[1]["min_prob"]):
        if p >= spec["min_prob"]:
            band = name
            break
    return PredictResponse(
        customer_id=None, churn_probability=p, risk_band=band, model=str(state.bundle["name"])
    )


@app.post("/predict/batch", tags=["model"])
def predict_batch(req: BatchPredictRequest) -> dict:
    _require_ready()
    rows = []
    for item in req.customers:
        payload = dict(state.defaults)
        payload.update({k: v for k, v in item.items() if k in state.defaults})
        rows.append(payload)
    X = pd.DataFrame(rows)[state.feature_cols]
    probs = state.model.predict_proba(X)[:, 1]
    return {
        "n": len(probs),
        "predictions": [
            {
                "index": i,
                "customer_id": req.customers[i].get("customer_id"),
                "churn_probability": float(p),
            }
            for i, p in enumerate(probs)
        ],
        "disclaimer": DISCLAIMER,
    }


@app.get("/customers/high-risk", tags=["retention"])
def high_risk(
    limit: int = Query(50, ge=1, le=1000),
    band: str | None = Query(None, description="Critical | High | Medium | Low"),
    min_mrr: float = Query(0.0, ge=0),
) -> dict:
    _require_ready()
    d = state.scored
    if band:
        d = d[d.risk_band == band]
    d = d[d.mrr >= min_mrr].nlargest(limit, "clv_at_risk")
    cols = [
        "customer_id", "churn_probability", "risk_band", "plan", "contract_type",
        "mrr", "arr", "clv", "clv_at_risk", "rfm_segment", "tenure_months",
    ]
    return {
        "count": int(len(d)),
        "customers": d[[c for c in cols if c in d.columns]].to_dict("records"),
        "disclaimer": DISCLAIMER,
    }


@app.get("/customers/{customer_id}", tags=["retention"])
def customer_detail(customer_id: str) -> dict:
    _require_ready()
    if state.recommendations is None:
        raise HTTPException(503, "Recommendations not built. Run `python scripts/run_pipeline.py --only recommend`.")
    payload = state.recommender.explain_customer(
        customer_id, state.recommendations, state.drivers
    )
    if not payload.get("found"):
        raise HTTPException(404, f"Unknown customer_id: {customer_id}")
    row = state.scored[state.scored.customer_id == customer_id]
    if not row.empty:
        r = row.iloc[0]
        payload["profile"] = {
            "plan": str(r.get("plan")),
            "contract_type": str(r.get("contract_type")),
            "region": str(r.get("region")),
            "industry": str(r.get("industry")),
            "tenure_months": int(r.get("tenure_months", 0)),
            "rfm_segment": str(r.get("rfm_segment")),
            "behaviour_segment": str(r.get("behaviour_segment")),
        }
    return payload


@app.get("/portfolio/summary", tags=["business"])
def portfolio() -> dict:
    _require_ready()
    return portfolio_summary(state.scored, state.cfg)


@app.get("/drivers/global", tags=["business"])
def global_drivers() -> dict:
    _require_ready()
    if state.global_importance is None:
        raise HTTPException(503, "SHAP artefacts not built. Run `python scripts/run_pipeline.py --only explain`.")
    return {
        "driver_families": state.global_importance.to_dict("records"),
        "disclaimer": DISCLAIMER,
    }


@app.get("/campaign/optimize", tags=["business"])
def optimize_campaign(
    budget: float = Query(150000.0, gt=0),
    min_roi: float = Query(1.0, ge=0),
) -> dict:
    """Re-run the budget allocation at a different budget / ROI floor."""
    _require_ready()
    rec = state.recommender
    candidates = rec.candidate_table(state.scored, state.drivers)
    if candidates.empty:
        raise HTTPException(503, "No play candidates. Run `python scripts/run_pipeline.py --only explain` first.")
    best = rec.best_play_per_customer(candidates)
    allocated = rec.allocate_budget(best, budget=budget, min_roi=min_roi)
    return rec.campaign_summary(allocated, budget=budget)


@app.get("/campaign/experiment-design", tags=["business"])
def experiment(mde: float = Query(0.20, gt=0, lt=1)) -> dict:
    """Sample size needed to validate the assumed uplift for real."""
    _require_ready()
    return experiment_design(state.scored, state.cfg, mde=mde)


@app.get("/segments", tags=["business"])
def segments() -> dict:
    _require_ready()
    d = state.scored
    out = (
        d.groupby("rfm_segment")
        .agg(
            customers=("customer_id", "size"),
            avg_churn_probability=("churn_probability", "mean"),
            total_mrr=("mrr", "sum"),
            clv_at_risk=("clv_at_risk", "sum"),
        )
        .reset_index()
        .sort_values("clv_at_risk", ascending=False)
    )
    return {"segments": out.to_dict("records"), "disclaimer": DISCLAIMER}


if __name__ == "__main__":
    import os

    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=False,
    )
