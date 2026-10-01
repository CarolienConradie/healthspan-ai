"""HealthSpan AI FastAPI backend."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.backend import content, explorer_data, findings, inference
from app.backend.artifacts import RUNTIME_FILES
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
#
# Port 5176 is the one vite.config.ts actually serves. The default named 5173
# — Vite's stock port, which this project does not use — and the mismatch was
# masked because `npm run dev` proxies /api, making requests same-origin. It
# surfaces the moment VITE_API_BASE points the frontend straight at the API,
# which is exactly what the deployment notes tell you to do.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in os.environ.get("CORS_ORIGINS", "http://localhost:5176,http://127.0.0.1:5176").split(",")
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


# Reporting names for the registered runtime files. Only a label: the set of
# files reported on comes from RUNTIME_FILES, so an entry missing here is still
# checked, just under its file stem.
_ARTIFACT_LABELS = {
    "reports/eda/eda_summary.json": "eda_summary",
    "artifacts/explainability/global_importance.json": "global_importance",
    "artifacts/models/train_summary.json": "train_summary",
    "artifacts/models/metrics.json": "metrics",
    "artifacts/models/fairness_report.csv": "fairness",
    "artifacts/models/logistic_female_calibrated.joblib": "model_female",
    "artifacts/models/logistic_male_calibrated.joblib": "model_male",
    "artifacts/models/logistic_female_calibrated_test_prob.npy": "reference_female",
    "artifacts/models/logistic_male_calibrated_test_prob.npy": "reference_male",
    "artifacts/models/X_test_female.parquet": "explain_background_female",
    "artifacts/models/X_test_male.parquet": "explain_background_male",
}


def _runtime_artifact_paths() -> dict[str, Path]:
    """Every registered runtime file, resolved through the path helpers.

    RUNTIME_FILES is repo-relative because that is what the Docker build
    context and the CI check compare against; the path helpers are what let
    ARTIFACTS_DIR relocate them at runtime. Iterating the registry rather than
    a local list is the point: a file added to the runtime is reported on here
    without anyone remembering to add it.
    """
    roots = {
        "artifacts/models/": model_artifacts_dir,
        "artifacts/explainability/": explainability_dir,
        "reports/": reports_dir,
    }
    resolved: dict[str, Path] = {}
    for relative in RUNTIME_FILES:
        for prefix, root in roots.items():
            if relative.startswith(prefix):
                label = _ARTIFACT_LABELS.get(relative, Path(relative).stem)
                resolved[label] = root() / relative[len(prefix) :]
                break
        else:  # pragma: no cover - a new root would need a mapping here
            raise KeyError(f"No root mapped for runtime artifact {relative!r}")
    return resolved


@app.get("/api/ready")
def ready() -> dict:
    """Readiness probe: reports which artifacts are present.

    Distinct from /api/health, which only says the process is up. This tells a
    deployment (and the frontend) whether the model-backed routes will work.

    Driven off ``artifacts.RUNTIME_FILES`` rather than a list kept here. This
    route used to hold its own copy, so the registry that exists to stop the
    three consumers drifting apart was consulted by only two of them — and a
    file added to the runtime but not to that hand-written copy left readiness
    reporting healthy while /api/predict answered 503.
    """
    present = {
        name: path.is_file() for name, path in _runtime_artifact_paths().items()
    }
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
        probability, estimator_source = inference.predict(profile)
        explanation, explainer_source = inference.explain(profile)
        # The estimator and the explainer fall back independently, so the
        # response reports "sex" only when both came from the profile's sex.
        # Reporting the estimator alone let pooled contributions ship under a
        # model_source of "sex".
        model_source: Literal["sex", "pooled"] = (
            "sex"
            if estimator_source == "sex" and explainer_source == "sex"
            else "pooled"
        )
        reference = inference.reference_distribution(sex, inference.model_key())
        threshold = inference.screening_threshold(sex, inference.model_key())
        percentile = inference.percentile_of(probability, sex)
        flagged, found = inference.screening_cost(sex, inference.model_key())
        # Optional: absent replicate artifacts cost the interval, not the
        # response. Kept inside the guard anyway so a half-written artifact
        # degrades the same way everything else here does.
        interval = inference.predict_interval(profile)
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
        probability_lo=interval["lo"] if interval else None,
        probability_hi=interval["hi"] if interval else None,
        interval_method=interval["method"] if interval else None,
        interval_replicates=interval["replicates"] if interval else None,
        interval_meaning=inference.INTERVAL_MEANING if interval else None,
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
