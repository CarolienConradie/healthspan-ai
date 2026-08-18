"""Contract tests for the FastAPI backend (require trained artifacts)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.backend.main import app
from tests.conftest import requires_artifacts, requires_dataset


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


@requires_artifacts
def test_dataset_summary(client):
    """Prevalence is plausible and its CI brackets the point estimate.

    Asserting a range rather than a hard-coded constant: the estimate legitimately
    moves whenever the analytic cycles or weighting change, and a test that has to
    be edited on every such change tests the fixture, not the code.
    """
    data = client.get("/api/dataset").json()
    prevalence = data["weighted_prevalence_pct"]
    low, high = data["prevalence_ci"]
    assert 5.0 < prevalence < 12.0
    assert low < prevalence < high
    assert data["n_respondents"] > 30000


@requires_artifacts
def test_models_metrics(client):
    """Each model reports a bootstrap interval and a usable screening point."""
    data = client.get("/api/models/metrics").json()
    assert "logistic" in data

    auc = data["logistic"]["roc_auc"]
    assert 0.7 < auc["point"] < 0.9
    assert auc["lo"] < auc["point"] < auc["hi"]

    # The screening operating point must actually recover cases: the whole
    # reason for tuning the threshold was that 0.5 recovered almost none.
    screening = data["logistic"]["operating_points"]["target_sensitivity"]
    assert screening["sensitivity"] > 0.7
    assert screening["threshold"] < 0.5


@requires_dataset
def test_explorer_records(client):
    records = client.get("/api/explorer").json()
    assert isinstance(records, list) and len(records) > 20
    assert any(r.get("grouping") == "sex" for r in records)


@requires_dataset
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


@requires_dataset
def test_dataset_by_sex(client):
    data = client.get("/api/dataset/by_sex").json()
    female = data["sex"]["Female"]
    male = data["sex"]["Male"]
    # Women's prevalence exceeds men's by several points in every published
    # NHANES cycle; that ordering is the invariant worth pinning, not the exact
    # value, which shifts with the analytic cycle set.
    assert female["prevalence_pct"] > male["prevalence_pct"] + 2.0
    assert 5.0 < female["prevalence_pct"] < 15.0
    assert 2.0 < male["prevalence_pct"] < 10.0
    assert female["n"] > 15000 and male["n"] > 14000
    assert "Trouble sleeping (OR)" in data["associations"]["Female"]


def test_research_and_methodology(client):
    assert client.get("/api/research").status_code == 200
    assert client.get("/api/methodology").status_code == 200
    assert client.get("/api/ethics").status_code == 200


@requires_artifacts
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


@requires_artifacts
def test_predict_is_sex_specific(client):
    """Identical profiles must use separate models per sex (different results)."""
    female = client.post("/api/predict", json=VALID_PROFILE).json()
    male = client.post(
        "/api/predict", json={**VALID_PROFILE, "sex": "Male"}
    ).json()
    assert female["probability"] != male["probability"]


def test_ready_reports_missing_artifacts(tmp_path, monkeypatch):
    """/api/ready degrades honestly when the training pipeline has not run."""
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    import importlib

    from src.utils import paths

    importlib.reload(paths)
    from app.backend import main as main_module

    importlib.reload(main_module)
    client = TestClient(main_module.app)

    body = client.get("/api/ready").json()
    assert body["ready"] is False
    assert "model_female" in body["missing"]

    response = client.get("/api/models/metrics")
    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "artifact_unavailable"
    assert "healthspan-evaluate" in response.json()["detail"]["hint"]

    monkeypatch.delenv("ARTIFACTS_DIR")
    importlib.reload(paths)
    importlib.reload(main_module)


@requires_artifacts
def test_explanation_is_one_row_per_variable(client):
    """One-hot dummies must be collapsed back to the question a reader knows.

    Reported per encoded column, a profile answering "Yes" also shows a
    contribution for the *No* dummy — two rows for one question, often with the
    same sign. Aggregating is what makes the explanation readable, and because
    the model is additive in log-odds the parts must still sum to the whole.
    """
    body = client.post("/api/predict", json={"sex": "Female"}).json()
    features = [item["feature"] for item in body["explanation"]]

    assert len(features) == len(set(features)), "a variable appears twice"
    assert not any("__" in f for f in features), "encoded column leaked through"
    assert "told_trouble_sleeping" in features


@requires_artifacts
def test_explanation_preserves_additivity(client):
    """Aggregated contributions must sum to the unaggregated total."""
    from app.backend import inference
    from app.backend.schemas import ProfileInput

    profile = ProfileInput(sex="Female", sleep_hours=5, told_trouble_sleeping="Yes")
    aggregated = sum(i["contribution"] for i in inference.explain(profile))
    encoded = sum(i["contribution"] for i in inference._explain_encoded(profile))
    assert aggregated == pytest.approx(encoded, abs=1e-9)


@requires_artifacts
def test_prediction_carries_population_context(client):
    """A bare probability is not interpretable; the response must locate it."""
    body = client.post("/api/predict", json={"sex": "Female"}).json()

    assert 0 <= body["percentile"] <= 100
    assert 0 < body["population_median"] < 1
    # The screening cut-off is tuned, and at ~9% prevalence it is far below 0.5.
    assert body["screening_threshold"] < 0.5
