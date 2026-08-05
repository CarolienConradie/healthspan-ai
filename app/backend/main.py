"""HealthSpan AI FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.backend import content, explorer_data, inference
from app.backend.schemas import PredictResponse, ProfileInput
from src.utils.paths import figures_dir

app = FastAPI(
    title="HealthSpan AI API",
    description="Explainable ML on NHANES 2005-2023, models trained on 2005-2020 "
    "(research/education only).",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parents[2]
EDA_SUMMARY = ROOT / "reports" / "eda" / "eda_summary.json"
TRAIN_SUMMARY = ROOT / "artifacts" / "models" / "train_summary.json"
METRICS = ROOT / "artifacts" / "models" / "metrics.json"
FAIRNESS = ROOT / "artifacts" / "models" / "fairness_report.csv"
GLOBAL_IMPORTANCE = ROOT / "artifacts" / "explainability" / "global_importance.json"


def _read_json(path: Path):
    return json.loads(path.read_text())


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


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
    table = pd.read_csv(FAIRNESS)
    return table.to_dict("records")


@app.get("/api/models/importance")
def importance() -> dict:
    return _read_json(GLOBAL_IMPORTANCE)


@app.post("/api/predict", response_model=PredictResponse)
def predict(profile: ProfileInput) -> PredictResponse:
    probability = inference.predict(profile)
    explanation = inference.explain(profile)
    return PredictResponse(
        probability=probability,
        predicted_elevated=probability >= 0.5,
        explanation=explanation,
        disclaimer=inference.DISCLAIMER,
    )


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
