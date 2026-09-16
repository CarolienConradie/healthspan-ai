"""HealthSpan AI FastAPI backend."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.backend import content, explorer_data, findings, inference
from app.backend.schemas import DEFAULTS, PredictResponse, ProfileInput
from src.utils.paths import (
    explainability_dir,
    figures_dir,
    model_artifacts_dir,
    reports_dir,
)

app = FastAPI(
    title="HealthSpan AI API",
    description="Explainable ML on NHANES 2005-2023, models trained on 2005-2020 "
    "(research/education only).",
    version="0.1.0",
)

# Browsers enforce the same-origin policy, so a deployment must explicitly
# allow the origin serving the frontend. The default is the two local dev
# origins; a hosted API sets CORS_ORIGINS to its frontend's origin(s) to avoid
# accepting arbitrary websites. No credentials are used, so "*" would work, but
# an explicit list keeps the contract visible.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if o.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

EDA_SUMMARY = reports_dir() / "eda" / "eda_summary.json"
TRAIN_SUMMARY = model_artifacts_dir() / "train_summary.json"
METRICS = model_artifacts_dir() / "metrics.json"
FAIRNESS = model_artifacts_dir() / "fairness_report.csv"
GLOBAL_IMPORTANCE = explainability_dir() / "global_importance.json"

# Artifacts are produced by the training pipeline, not committed. If the API is
# started before `healthspan-train` has run, every model-backed route would
# otherwise fail with an opaque 500 and a stack trace. Instead we detect the
# missing artifact and return a 503 that names the command that creates it.
_BUILD_HINT = {
    EDA_SUMMARY: "healthspan-eda",
    TRAIN_SUMMARY: "healthspan-train",
    METRICS: "healthspan-evaluate",
    FAIRNESS: "healthspan-fairness",
    GLOBAL_IMPORTANCE: "healthspan-explain",
}


def _require(path: Path) -> Path:
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail={
                "error": "artifact_unavailable",
                "missing": path.name,
                "hint": f"Run `{_BUILD_HINT.get(path, 'healthspan-build')}` to generate it.",
            },
        )
    return path


def _read_json(path: Path):
    return json.loads(_require(path).read_text())


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/ready")
def ready() -> dict:
    """Readiness probe: reports which artifacts are present.

    Distinct from /api/health, which only says the process is up. This tells a
    deployment (and the frontend) whether the model-backed routes will work.
    """
    models = model_artifacts_dir()
    artifacts = {
        "eda_summary": EDA_SUMMARY,
        "train_summary": TRAIN_SUMMARY,
        "metrics": METRICS,
        "fairness": FAIRNESS,
        "global_importance": GLOBAL_IMPORTANCE,
        "model_female": models / "logistic_female_calibrated.joblib",
        "model_male": models / "logistic_male_calibrated.joblib",
        # /api/predict needs more than the estimator: the held-out
        # probabilities that place a prediction in the population, and the
        # background sets the SHAP explainer is built on. Reporting ready
        # without them once let a container serve 500s while claiming health.
        "reference_female": models / "logistic_female_calibrated_test_prob.npy",
        "reference_male": models / "logistic_male_calibrated_test_prob.npy",
        "explain_background_female": models / "X_test_female.parquet",
        "explain_background_male": models / "X_test_male.parquet",
    }
    present = {name: path.is_file() for name, path in artifacts.items()}
    return {
        "ready": all(present.values()),
        "artifacts": present,
        "missing": sorted(n for n, ok in present.items() if not ok),
    }


@app.get("/api/figures/{name}")
def figure(name: str) -> FileResponse:
    path = (figures_dir() / name).resolve()
    if figures_dir() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(path, media_type="image/png")


@app.get("/api/dataset")
def dataset() -> dict:
    return _read_json(EDA_SUMMARY)


@app.get("/api/dataset/by_sex")
def dataset_by_sex() -> dict:
    return explorer_data.dataset_by_sex()


@app.get("/api/explorer")
def explorer() -> list[dict]:
    return explorer_data.explorer_by_sex()


@app.get("/api/models/summary")
def model_summary() -> dict:
    return _read_json(TRAIN_SUMMARY)


@app.get("/api/models/metrics")
def model_metrics() -> dict:
    return _read_json(METRICS)


@app.get("/api/models/fairness")
def model_fairness() -> list[dict]:
    table = pd.read_csv(_require(FAIRNESS))
    return table.to_dict("records")


@app.get("/api/models/importance")
def importance() -> dict:
    return _read_json(GLOBAL_IMPORTANCE)


@app.post("/api/predict", response_model=PredictResponse)
def predict(profile: ProfileInput) -> PredictResponse:
    sex = profile.sex.lower()
    # Every artifact read for this response sits inside the guard. The
    # reference distribution and threshold used to be fetched after it, so a
    # partially built artifact set — models present, distributions missing —
    # escaped as a 500 with a stack trace instead of the 503 that names the
    # command to run. That is exactly the state the Docker image shipped in.
    try:
        probability, model_source = inference.predict(profile)
        explanation = inference.explain(profile)
        reference = inference.reference_distribution(sex, inference.model_key())
        threshold = inference.screening_threshold(sex, inference.model_key())
        percentile = inference.percentile_of(probability, sex)
        flagged, found = inference.screening_cost(sex, inference.model_key())
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "missing": Path(str(exc.filename or "")).name,
                "hint": "Run `healthspan-train` then `healthspan-sex-models`.",
            },
        ) from exc
    return PredictResponse(
        probability=probability,
        model_source=model_source,
        # Compared against the tuned screening threshold, not 0.5. At ~9%
        # prevalence a 0.5 cut-off flags almost nobody, so reporting against it
        # told the reader nothing.
        predicted_elevated=probability >= threshold,
        explanation=explanation,
        disclaimer=inference.DISCLAIMER,
        percentile=percentile,
        population_median=reference["median"],
        screening_threshold=threshold,
        flagged_per_1000=flagged,
        found_per_1000=found,
    )


@app.get("/api/predict/defaults")
def predict_defaults() -> dict:
    """Population defaults used for any field the caller omits.

    Surfaced so the form can pre-fill instead of demanding twenty inputs, and
    so the reference values are visible rather than hidden in the schema.
    """
    return {
        "defaults": DEFAULTS,
        "note": (
            "Numeric values are medians and categorical values are modes over "
            "the analytic NHANES cycles (2005-2020). They describe the survey "
            "population, not any individual."
        ),
    }


@app.get("/api/predict/personas")
def predict_personas() -> list[dict]:
    """Synthetic example profiles for one-click demonstration."""
    return content.PERSONAS


@app.get("/api/findings")
def findings_data() -> dict:
    """Narrative findings, computed from the analysis artifacts.

    Kept separate from the static prose in /api/research so the figures on the
    page can never drift from the model that produced them.
    """
    return findings.findings()


@app.get("/api/research")
def research() -> dict:
    return content.RESEARCH


@app.get("/api/methodology")
def methodology() -> dict:
    return content.METHODOLOGY


@app.get("/api/ethics")
def ethics() -> dict:
    return content.ETHICS


def main() -> None:
    import uvicorn

    uvicorn.run("app.backend.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
