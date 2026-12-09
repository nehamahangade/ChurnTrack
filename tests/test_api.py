"""The API must serve decisions, not just scores — and never drop the disclaimer."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    try:
        import api.main as m
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"API not importable: {exc}")
    with TestClient(m.app) as c:
        if not c.get("/health").json()["artefacts_loaded"]:
            pytest.skip("artefacts not built — run `python scripts/run_pipeline.py`")
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_model_info_exposes_metrics(client):
    j = client.get("/model/info").json()
    assert j["metrics"]["roc_auc"] > 0.65
    assert j["n_features"] > 20


def test_predict_by_customer_id(client):
    cid = client.get("/customers/high-risk?limit=1").json()["customers"][0]["customer_id"]
    j = client.post("/predict", json={"customer_id": cid}).json()
    assert 0.0 <= j["churn_probability"] <= 1.0
    assert j["disclaimer"]


def test_predict_from_partial_features(client):
    j = client.post("/predict", json={"features": {"is_month_to_month": 1,
                                                   "login_decline_3m": 0.9}}).json()
    assert 0.0 <= j["churn_probability"] <= 1.0


def test_unknown_customer_returns_404(client):
    assert client.post("/predict", json={"customer_id": "CUST-NOPE"}).status_code == 404
    assert client.get("/customers/CUST-NOPE").status_code == 404


def test_predict_requires_some_input(client):
    assert client.post("/predict", json={}).status_code == 400


def test_customer_detail_includes_reasons_and_a_play(client):
    cid = client.get("/customers/high-risk?limit=1").json()["customers"][0]["customer_id"]
    j = client.get(f"/customers/{cid}").json()
    assert j["found"] and len(j["why"]) >= 1
    assert "recommended_play" in j and j["recommended_play"]["label"]


def test_high_risk_is_sorted_by_value_at_risk(client):
    rows = client.get("/customers/high-risk?limit=20").json()["customers"]
    vals = [r["clv_at_risk"] for r in rows]
    assert vals == sorted(vals, reverse=True)


def test_portfolio_summary_is_internally_consistent(client):
    j = client.get("/portfolio/summary").json()
    assert 0 < j["arr_at_risk"] < j["total_arr"]
    assert j["disclaimer"]


def test_campaign_optimiser_respects_budget(client):
    j = client.get("/campaign/optimize?budget=50000").json()
    assert j["spend"] <= 50000 + 1e-6
    assert j["expected_roi"] > 0


def test_bigger_budget_never_saves_less(client):
    small = client.get("/campaign/optimize?budget=25000").json()
    big = client.get("/campaign/optimize?budget=200000").json()
    assert big["expected_value_saved"] >= small["expected_value_saved"]
