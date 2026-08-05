"""Contract tests for the FastAPI backend (require trained artifacts)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


VALID_PROFILE = {
    "age_years": 45.0,
    "sex": "Female",
    "race_ethnicity": "Non-Hispanic White",
    "education": "College graduate or above",
    "marital_status": "Married",
    "poverty_income_ratio": 4.0,
    "sleep_hours": 7.5,
    "told_trouble_sleeping": "No",
    "daytime_sleepiness": "Never",
    "snoring_frequency": "Never",
    "snort_stop_breathing_frequency": "Never",
    "sedentary_minutes": 240.0,
    "smoking_status": "Not at all",
    "drinking_frequency": 1.0,
    "drinks_per_day_when_drinking": 0.0,
    "diabetes_status": "No",
    "bmi": 24.0,
    "waist_circumference": 85.0,
    "systolic_bp": 120.0,
    "diastolic_bp": 80.0,
    "conditions": [],
}


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_dataset_summary(client):
    data = client.get("/api/dataset").json()
    assert data["weighted_prevalence_pct"] == pytest.approx(7.87, abs=0.01)
    assert data["n_respondents"] > 30000


def test_models_metrics(client):
    data = client.get("/api/models/metrics").json()
    assert "logistic" in data
    assert 0.7 < data["logistic"]["roc_auc"] < 0.9


def test_explorer_records(client):
    records = client.get("/api/explorer").json()
    assert isinstance(records, list) and len(records) > 20
    assert any(r.get("grouping") == "sex" for r in records)


def test_explorer_is_sex_specific(client):
    records = client.get("/api/explorer").json()
    sexes = {r.get("sex") for r in records}
    assert {"All", "Female", "Male"} <= sexes
    by_age_female = [
        r for r in records if r["grouping"] == "age_group" and r["sex"] == "Female"
    ]
    by_age_male = [
        r for r in records if r["grouping"] == "age_group" and r["sex"] == "Male"
    ]
    assert by_age_female and by_age_male
    assert by_age_female[0]["estimate"] != by_age_male[0]["estimate"]


def test_dataset_by_sex(client):
    data = client.get("/api/dataset/by_sex").json()
    female = data["sex"]["Female"]
    male = data["sex"]["Male"]
    assert female["prevalence_pct"] == pytest.approx(9.81, abs=0.05)
    assert male["prevalence_pct"] == pytest.approx(5.83, abs=0.05)
    assert female["n"] > 15000 and male["n"] > 14000
    assert "Trouble sleeping (OR)" in data["associations"]["Female"]


def test_research_and_methodology(client):
    assert client.get("/api/research").status_code == 200
    assert client.get("/api/methodology").status_code == 200
    assert client.get("/api/ethics").status_code == 200


def test_predict_valid_profile(client):
    resp = client.post("/api/predict", json=VALID_PROFILE)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["predicted_elevated"], bool)
    assert len(body["explanation"]) > 0
    top = body["explanation"][0]
    assert {"feature", "value", "contribution"} <= set(top.keys())


def test_predict_rejects_invalid_values(client):
    bad = {**VALID_PROFILE, "age_years": 15}
    assert client.post("/api/predict", json=bad).status_code == 422
    bad2 = {**VALID_PROFILE, "sex": "Other"}
    assert client.post("/api/predict", json=bad2).status_code == 422


def test_predict_is_sex_specific(client):
    """Identical profiles must use separate models per sex (different results)."""
    female = client.post("/api/predict", json=VALID_PROFILE).json()
    male = client.post(
        "/api/predict", json={**VALID_PROFILE, "sex": "Male"}
    ).json()
    assert female["probability"] != male["probability"]
