"""Model loading, synthetic-profile prediction and local explanation.

The deployed estimator is a **sex-specific** isotonic-calibrated logistic
regression: a separate model is fit for women and men (their associations and
prevalence differ materially). The API dispatches to the model matching the
profile's sex, so females and males are treated differently. Local explanations
use a LinearExplainer on the sex-specific uncalibrated logistic so contributions
are additive log-odds units.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from app.backend.schemas import CONDITIONS, ProfileInput
from src.features.build_features import build_features
from src.utils.paths import model_artifacts_dir

ARTIFACT_DIR = model_artifacts_dir()
DISCLAIMER = (
    "Research/education only. This is an estimated likelihood of elevated "
    "depressive symptoms from population-level survey data, not a diagnosis or "
    "medical advice. Predictions use a model trained on the respondent's sex."
)
_PA_DOMAINS = [
    "vigorous_work",
    "moderate_work",
    "walk_bicycle",
    "vigorous_recreation",
    "moderate_recreation",
]
_CAT_COLS = [
    "sex",
    "race_ethnicity",
    "education",
    "marital_status",
    "snoring_frequency",
    "snort_stop_breathing_frequency",
    "told_trouble_sleeping",
    "daytime_sleepiness",
    "smoking_status",
    "diabetes_status",
]


def _sex(profile: ProfileInput) -> str:
    return profile.sex.lower()


def _model_key() -> tuple[int, ...]:
    """Model artifact mtimes so rebuilt artifacts refresh the cache."""
    def ts(path: Path) -> int:
        return int(path.stat().st_mtime_ns) if path.exists() else 0

    return tuple(
        ts(ARTIFACT_DIR / f.replace("{sex}", sex))
        for f in (
            "logistic_{sex}_calibrated.joblib",
            "logistic_{sex}.joblib",
            "X_test_{sex}.parquet",
        )
        for sex in ("female", "male")
    )


@lru_cache(maxsize=2)
def load_pipeline(sex: str, version: tuple):
    path = ARTIFACT_DIR / f"logistic_{sex}_calibrated.joblib"
    if path.exists():
        return joblib.load(path)
    return joblib.load(ARTIFACT_DIR / "logistic_calibrated.joblib")


@lru_cache(maxsize=2)
def _load_raw_logistic(sex: str, version: tuple):
    path = ARTIFACT_DIR / f"logistic_{sex}.joblib"
    if path.exists():
        return joblib.load(path)
    return joblib.load(ARTIFACT_DIR / "logistic.joblib")


def profile_to_frame(p: ProfileInput) -> pd.DataFrame:
    row: dict = {
        "age_years": p.age_years,
        "sleep_hours": p.sleep_hours,
        "sedentary_minutes": p.sedentary_minutes,
        "drinking_frequency": p.drinking_frequency,
        "drinks_per_day_when_drinking": p.drinks_per_day_when_drinking,
        "bmi": p.bmi,
        "waist_circumference": p.waist_circumference,
        "systolic_bp": p.systolic_bp,
        "diastolic_bp": p.diastolic_bp,
        "poverty_income_ratio": p.poverty_income_ratio,
    }
    for col in _CAT_COLS:
        row[col] = getattr(p, col)
    for cond in CONDITIONS:
        row[f"condition_{cond}"] = 1.0 if cond in p.conditions else 0.0
    for domain in _PA_DOMAINS:
        days = getattr(p, f"pa_{domain}_days")
        mins = getattr(p, f"pa_{domain}_minutes")
        active = 1.0 if days > 0 and mins > 0 else 0.0
        row[f"pa_{domain}"] = active
        row[f"pa_{domain}_days"] = days
        row[f"pa_{domain}_minutes"] = mins
    return build_features(pd.DataFrame([row]))


def predict(p: ProfileInput) -> float:
    frame = profile_to_frame(p)
    return float(load_pipeline(_sex(p), _model_key()).predict_proba(frame)[0, 1])


@lru_cache(maxsize=2)
def _load_explainer(sex: str, version: tuple):
    """Build the SHAP explainer once per sex.

    The background set is the sex-specific test split, so constructing the
    explainer means reading a parquet and running the full preprocessor over
    several thousand rows. That is identical for every request, so it is built
    once and cached alongside the feature names. The cache key carries the same
    artifact mtimes as the model caches, so retraining still invalidates it.
    """
    pipe = _load_raw_logistic(sex, version)
    pre = pipe.named_steps["pre"]
    background = pd.read_parquet(ARTIFACT_DIR / f"X_test_{sex}.parquet")
    explainer = shap.LinearExplainer(pipe.named_steps["clf"], pre.transform(background))
    return explainer, pre, pre.get_feature_names_out()


def explain(p: ProfileInput) -> list[dict]:
    explainer, pre, names = _load_explainer(_sex(p), _model_key())
    frame = profile_to_frame(p)
    values = explainer.shap_values(pre.transform(frame))[0]
    order = np.argsort(-np.abs(values))
    return [
        {
            "feature": names[i],
            "value": _feature_value(names[i], frame),
            "contribution": float(values[i]),
        }
        for i in order
    ]


def _feature_value(name: str, frame: pd.DataFrame):
    parts = name.split("__", 1)
    prefix, label = parts if len(parts) == 2 else ("num", name)
    if prefix in {"num", "bin"}:
        return frame[label].iloc[0] if label in frame.columns else None
    if prefix == "cat":
        for col in _CAT_COLS:
            if label.startswith(f"{col}_"):
                cat = label[len(col) + 1 :]
                if col in frame.columns:
                    return 1.0 if str(frame[col].iloc[0]) == cat else 0.0
    return None
