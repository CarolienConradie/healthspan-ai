"""Contract tests for the FastAPI backend (require trained artifacts)."""

from __future__ import annotations

from pathlib import Path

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
    # Sources name files in the repository, not on the serving machine: these
    # were absolute paths, which published the host's home directory.
    assert data["sources"] == [
        "app/backend/explorer_data.py",
        "data/processed/analytical_dataset.parquet",
    ]


def test_research_and_methodology(client):
    assert client.get("/api/research").status_code == 200
    assert client.get("/api/methodology").status_code == 200
    assert client.get("/api/ethics").status_code == 200


def test_cors_allows_only_the_configured_origins(client):
    """A hosted API must not accept arbitrary browser origins.

    The default allowlist is the two local dev origins on the port
    vite.config.ts actually serves. That is the contract CORS_ORIGINS exists to
    override at deploy time — a wildcard would leave any website able to read
    responses.
    """
    allowed = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5176",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5176"

    denied = client.options(
        "/api/health",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in denied.headers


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


@requires_artifacts
def test_predict_discloses_which_model_served_the_prediction(client):
    """The response must name the model source: sex-specific or pooled."""
    body = client.post("/api/predict", json=VALID_PROFILE).json()

    assert body["model_source"] == "sex"


def test_load_pipeline_discloses_the_pooled_fallback(tmp_path, monkeypatch):
    """When the per-sex artifact is missing, the fallback must say so.

    load_pipeline serves the pooled estimator rather than failing, so a
    half-built artifact set still answers. That is only honest if the caller
    can tell which model produced the probability; the source travels with the
    pipeline instead of the fallback masquerading as the sex model.
    """
    import importlib

    import joblib

    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    from src.utils import paths

    importlib.reload(paths)
    from app.backend import inference as inference_module

    importlib.reload(inference_module)

    models = tmp_path / "models"
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump("sex model", models / "logistic_female_calibrated.joblib")
    joblib.dump("sex model", models / "logistic_male_calibrated.joblib")

    key = inference_module.model_key()
    pipe, source = inference_module.load_pipeline("female", key)
    assert source == "sex"

    # Withdraw the per-sex artifacts and leave only the older pooled model: the
    # next call must disclose the pooled source, not silently switch.
    (models / "logistic_female_calibrated.joblib").unlink()
    (models / "logistic_male_calibrated.joblib").unlink()
    joblib.dump("pooled model", models / "logistic_calibrated.joblib")
    stale = inference_module.model_key()
    pipe, source = inference_module.load_pipeline("female", stale)
    assert source == "pooled"

    monkeypatch.delenv("ARTIFACTS_DIR")
    importlib.reload(paths)
    importlib.reload(inference_module)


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


def _reload_backend():
    """Rebuild the backend's module-level paths against the current ARTIFACTS_DIR.

    ``inference`` has to be reloaded too, and that is easy to miss. It resolves
    ``ARTIFACT_DIR`` once at import (inference.py) and caches loaded models on
    it, while ``main.ready`` calls ``model_artifacts_dir()` per request. So
    reloading only paths+main moved readiness onto the temporary root and left
    every inference path still reading the real repo artifacts — which made the
    artifact-withholding tests assert against a directory they were not using.

    Reloading rebuilds the lru_cache wrappers as a side effect, so no cached
    model survives into the next case.
    """
    import importlib

    from src.utils import paths

    importlib.reload(paths)
    from app.backend import inference

    importlib.reload(inference)
    from app.backend import main as main_module

    importlib.reload(main_module)
    return main_module


def _lay_out(root, relative_files):
    """Create empty stand-ins under `root` for repo-relative artifacts/ paths."""
    for rel in relative_files:
        path = root / Path(rel).relative_to("artifacts")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")


def test_ready_checks_every_artifact_the_runtime_loads(tmp_path, monkeypatch):
    """Readiness must cover the whole runtime set, not just the estimators.

    It once listed the two models but neither the reference distributions nor
    the SHAP background sets, so a container missing them reported itself
    healthy and then returned 500 from /api/predict. Withholding one file at a
    time is what pins that down: any path in the registry that /api/ready does
    not consult leaves it claiming ready with the file absent.

    Scoped to the artifacts/-rooted files because those are the ones
    ARTIFACTS_DIR can relocate; the report files live at a fixed repo path.
    """
    from app.backend.artifacts import EXPLAINABILITY_FILES, MODEL_FILES

    under_artifacts = EXPLAINABILITY_FILES + MODEL_FILES
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))

    for withheld in under_artifacts:
        root = tmp_path / Path(withheld).name  # a fresh root per case
        _lay_out(root, [f for f in under_artifacts if f != withheld])
        monkeypatch.setenv("ARTIFACTS_DIR", str(root))
        main_module = _reload_backend()

        body = TestClient(main_module.app).get("/api/ready").json()
        assert body["ready"] is False, f"/api/ready ignores {withheld}"

    monkeypatch.delenv("ARTIFACTS_DIR")
    _reload_backend()


def test_predict_degrades_to_503_when_an_artifact_is_missing(tmp_path, monkeypatch):
    """A half-built artifact set must 503, not 500.

    The models can load while the files predict needs alongside them do not —
    precisely what the Docker image shipped, since a .dockerignore pattern
    dropped the reference distributions. The reference and threshold lookups
    sat outside the FileNotFoundError guard, so that state escaped as a stack
    trace instead of the 503 that names the command to run.
    """
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    main_module = _reload_backend()

    missing = tmp_path / "models" / "logistic_female_calibrated_test_prob.npy"
    inference = main_module.inference
    # The estimator loads; the distribution beside it does not.
    monkeypatch.setattr(inference, "predict", lambda profile: (0.1, "sex"))
    monkeypatch.setattr(inference, "explain", lambda profile: ([], "sex"))
    monkeypatch.setattr(inference, "model_key", lambda: ())

    def _absent(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", str(missing))

    monkeypatch.setattr(inference, "reference_distribution", _absent)

    client = TestClient(main_module.app, raise_server_exceptions=False)
    response = client.post("/api/predict", json={"sex": "Female"})

    assert response.status_code == 503, "a missing artifact escaped as a 500"
    detail = response.json()["detail"]
    assert detail["error"] == "model_unavailable"
    assert detail["missing"] == missing.name
    assert "healthspan-sex-models" in detail["hint"]

    monkeypatch.delenv("ARTIFACTS_DIR")
    _reload_backend()


def test_screening_threshold_is_read_per_sex(tmp_path, monkeypatch):
    """Each sex is scored against its own cut-off, not the pooled one.

    The lookup took a `sex` argument and ignored it, returning the pooled
    logistic's threshold for everyone. Because the deployed probabilities sit
    on different scales per sex, that one number missed the sensitivity target
    in opposite directions. Distinct per-sex values in the artifact must reach
    the caller distinctly.
    """
    import importlib
    import json

    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    from src.utils import paths

    importlib.reload(paths)
    from app.backend import inference as inference_module

    importlib.reload(inference_module)

    models = tmp_path / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "sex_models_metrics.json").write_text(
        json.dumps(
            {
                "Female": {"operating_points": {"target_sensitivity": {"threshold": 0.11}}},
                "Male": {"operating_points": {"target_sensitivity": {"threshold": 0.04}}},
            }
        )
    )
    (models / "metrics.json").write_text(
        json.dumps({"logistic": {"operating_points": {"target_sensitivity": {"threshold": 0.99}}}})
    )

    key = inference_module.model_key()
    assert inference_module.screening_threshold("female", key) == 0.11
    assert inference_module.screening_threshold("male", key) == 0.04

    # Without per-sex operating points, the pooled cut-off is the fallback
    # rather than a hard failure — older artifact sets still serve.
    (models / "sex_models_metrics.json").write_text(json.dumps({"Female": {}, "Male": {}}))
    stale = inference_module.model_key()
    assert inference_module.screening_threshold("female", stale) == 0.99

    monkeypatch.delenv("ARTIFACTS_DIR")
    importlib.reload(paths)
    importlib.reload(inference_module)


@requires_artifacts
def test_screening_threshold_hits_its_target_for_both_sexes(client):
    """The published cut-off must actually achieve ~80% sensitivity per sex.

    The point of tuning a threshold is the operating point it buys. Asserting a
    band rather than a constant: the value moves whenever the models are
    refitted, and a test pinned to the number would test the fixture.
    """
    import json

    from src.utils.paths import model_artifacts_dir

    metrics = json.loads((model_artifacts_dir() / "sex_models_metrics.json").read_text())
    for sex in ("Female", "Male"):
        point = metrics[sex]["operating_points"]["target_sensitivity"]
        assert 0.74 <= point["sensitivity"] <= 0.86, f"{sex} misses the 0.80 target"
        assert point["threshold"] < 0.5

    female = metrics["Female"]["operating_points"]["target_sensitivity"]["threshold"]
    male = metrics["Male"]["operating_points"]["target_sensitivity"]["threshold"]
    # Men's prevalence is roughly half women's and the calibrator maps to it,
    # so a genuinely per-sex cut-off must sit lower for men. Equal values would
    # mean the pooled threshold had crept back in.
    assert male < female


@requires_artifacts
def test_prediction_states_what_the_cut_off_costs(client):
    """The flagged/found figures must belong to the cut-off beside them.

    The What-if page states what screening at this threshold would cost. Those
    numbers were written into the copy from the pooled model, so once the
    cut-off became sex-specific they described a different operating point than
    the threshold displayed next to them. They now travel with the response,
    and must stay tied to the sex whose model produced them.
    """
    import json

    from src.utils.paths import model_artifacts_dir

    metrics = json.loads((model_artifacts_dir() / "sex_models_metrics.json").read_text())
    for sex in ("Female", "Male"):
        body = client.post("/api/predict", json={"sex": sex}).json()
        point = metrics[sex]["operating_points"]["target_sensitivity"]

        assert body["screening_threshold"] == pytest.approx(point["threshold"])
        assert body["flagged_per_1000"] == pytest.approx(point["flagged_rate"] * 1000)
        # Most flags are false at this operating point — that is the trade the
        # page is there to state, so the ordering matters.
        assert 0 < body["found_per_1000"] < body["flagged_per_1000"]

    female = client.post("/api/predict", json={"sex": "Female"}).json()
    male = client.post("/api/predict", json={"sex": "Male"}).json()
    assert female["found_per_1000"] != male["found_per_1000"]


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
    items, _ = inference.explain(profile)
    aggregated = sum(i["contribution"] for i in items)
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


@requires_artifacts
def test_runtime_registry_holds_everything_predict_opens(tmp_path, monkeypatch):
    """An artifacts root holding only RUNTIME_FILES must still serve a prediction.

    The registry is the one list /api/ready reports on and the CI context job
    checks against .dockerignore. A file the runtime opens but the registry
    omits is invisible to both at once: readiness calls the deployment healthy,
    CI stays green, and the container 503s on every prediction. That is how the
    reference distributions went missing from the image once already.

    Standing up a root that holds *only* the registered files is what exposes an
    omission. Withholding files one at a time cannot: that only ever checks the
    registry against itself.
    """
    import shutil

    from app.backend.artifacts import RUNTIME_FILES
    from src.utils.paths import REPO_ROOT

    root = tmp_path / "artifacts"
    for relative in RUNTIME_FILES:
        if not relative.startswith("artifacts/"):
            continue
        destination = root / Path(relative).relative_to("artifacts")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / relative, destination)

    monkeypatch.setenv("ARTIFACTS_DIR", str(root))
    main_module = _reload_backend()
    client = TestClient(main_module.app, raise_server_exceptions=False)

    assert client.get("/api/ready").json()["ready"] is True

    response = client.post("/api/predict", json={"sex": "Female"})
    assert response.status_code == 200, (
        f"/api/ready reported healthy but predict returned {response.status_code}: "
        f"{response.json()} — the registry omits a file the runtime opens"
    )

    monkeypatch.delenv("ARTIFACTS_DIR")
    _reload_backend()


@requires_artifacts
def test_unknown_profile_fields_are_rejected_not_ignored(client):
    """A misspelled field must 422, not quietly score the population default.

    Every field on ProfileInput has a population default, so an unrecognised
    key used to be dropped and the default silently substituted: the caller
    got a confident probability for a profile they did not describe. On a
    what-if tool that is the worst kind of wrong, because nothing in the
    response distinguishes it from a real answer.

    sleep_hours is the demonstration: 4 hours against the 7.5-hour default
    moves the probability by roughly a quarter of its own value.
    """
    typo = dict(VALID_PROFILE)
    typo.pop("sleep_hours")
    typo["sleep_hourz"] = 4.0

    response = client.post("/api/predict", json=typo)
    assert response.status_code == 422, (
        "an unknown field was accepted; the response scored the default "
        "instead of the value the caller sent"
    )
    assert "sleep_hourz" in response.text


@requires_artifacts
def test_model_source_covers_the_explainer_not_just_the_estimator(
    tmp_path, monkeypatch
):
    """A pooled *explanation* must be disclosed as plainly as a pooled score.

    Two fallbacks sit behind one response. load_pipeline picks the calibrated
    estimator that produces the probability; _load_raw_logistic picks the
    uncalibrated fit the SHAP explainer is built on. Either can drop to the
    pooled artifact independently.

    model_source only ever reflected the first, so withholding the per-sex raw
    fit returned a probability from the sex model, contributions from the
    pooled one, and model_source="sex" over the pair — the response asserting
    something about the explanation it had not checked.
    """
    import shutil

    from app.backend.artifacts import RUNTIME_FILES
    from src.utils.paths import REPO_ROOT

    root = tmp_path / "artifacts"
    withheld = "artifacts/models/logistic_female.joblib"
    # Everything registered except the female raw fit, plus the pooled models
    # it falls back to, which .dockerignore keeps out of the image but a local
    # checkout has from `healthspan-train`.
    for relative in (*RUNTIME_FILES, "artifacts/models/logistic.joblib"):
        if not relative.startswith("artifacts/") or relative == withheld:
            continue
        destination = root / Path(relative).relative_to("artifacts")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / relative, destination)

    monkeypatch.setenv("ARTIFACTS_DIR", str(root))
    main_module = _reload_backend()
    client = TestClient(main_module.app, raise_server_exceptions=False)

    body = client.post("/api/predict", json={"sex": "Female"}).json()

    assert body["explanation"], "expected the pooled explainer to still answer"
    assert body["model_source"] == "pooled", (
        "the explanation came from the pooled model but the response reported "
        f"model_source={body['model_source']!r}"
    )

    monkeypatch.delenv("ARTIFACTS_DIR")
    _reload_backend()


# ------------------------------------------------- design-based intervals

def test_predict_serves_an_interval_when_the_replicates_exist(client):
    """The probability must not travel alone when the artifacts allow better."""
    from src.models.intervals import load

    if load("Female") is None:
        pytest.skip("replicate artifacts not built — run `healthspan-intervals`")

    body = client.post("/api/predict", json={"sex": "Female", "age_years": 45}).json()

    assert body["probability_lo"] is not None
    assert body["probability_hi"] is not None
    assert body["probability_lo"] <= body["probability"] <= body["probability_hi"]
    assert body["interval_method"] == "rao-wu-rescaled-bootstrap"
    assert body["interval_replicates"] > 0


def test_the_served_interval_describes_the_model_not_the_person(client):
    """The ethics document forbids presenting this as an individual's range."""
    from src.models.intervals import load

    if load("Female") is None:
        pytest.skip("replicate artifacts not built — run `healthspan-intervals`")

    body = client.post("/api/predict", json={"sex": "Female", "age_years": 45}).json()
    assert "not a range for an individual" in body["interval_meaning"]


@requires_artifacts
def test_predict_still_answers_without_the_replicate_artifacts(client, monkeypatch):
    """They are optional: losing them costs the interval, not the response.

    Needs the *models* even though it removes the replicates: without any
    artifacts /api/predict correctly degrades to 503, so the 200 this asserts is
    only meaningful where there is a model to serve. CI has no artifacts and was
    red on exactly that.
    """
    from app.backend import inference

    monkeypatch.setattr(inference, "predict_interval", lambda profile: None)
    response = client.post("/api/predict", json={"sex": "Male", "age_years": 50})

    assert response.status_code == 200
    body = response.json()
    assert body["probability"] > 0
    assert body["probability_lo"] is None
    assert body["interval_method"] is None


def test_readiness_does_not_require_the_optional_interval_artifacts():
    """A deployment without them is ready — less informative, but ready.

    Listing them in RUNTIME_FILES would make /api/ready report false for an API
    that answers every route correctly.
    """
    from app.backend.artifacts import OPTIONAL_FILES, RUNTIME_FILES, SHIPPED_FILES

    assert not set(OPTIONAL_FILES) & set(RUNTIME_FILES)
    # But they must still be guaranteed to reach the image.
    assert set(OPTIONAL_FILES) <= set(SHIPPED_FILES)
    assert set(RUNTIME_FILES) <= set(SHIPPED_FILES)
