"""Model loading, synthetic-profile prediction and local explanation.

The deployed estimator is a **sex-specific** calibrated logistic regression: a
separate model is fit for women and men (their associations and prevalence
differ materially). The API dispatches to the model matching the profile's sex,
so females and males are treated differently, and scores it against that sex's
own screening cut-off. Local explanations use a LinearExplainer on the
sex-specific uncalibrated logistic so contributions are additive log-odds units.

The calibration method is chosen per sex at fit time, not fixed here — isotonic
and sigmoid are both fitted and the better-calibrated one kept, and they have
not always agreed across sexes. See ``src/models/sex_models.py``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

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
# Served alongside every interval. The distinction it draws is the one readers
# get wrong: this is uncertainty about the *model*, not about the person. An
# interval of 12-16% says the population rate for people answering this way is
# 12-16%; it says nothing about which side of it any individual falls.
INTERVAL_MEANING = (
    "How much this estimate would move if the survey had sampled different "
    "communities — not a range for an individual's own risk, which is far wider."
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


def model_key() -> tuple[int, ...]:
    """Model artifact mtimes so rebuilt artifacts refresh the cache."""

    def ts(path: Path) -> int:
        return int(path.stat().st_mtime_ns) if path.exists() else 0

    per_sex = tuple(
        ts(ARTIFACT_DIR / f.replace("{sex}", sex))
        for f in (
            "logistic_{sex}_calibrated.joblib",
            "logistic_{sex}.joblib",
            "X_test_{sex}.parquet",
        )
        for sex in ("female", "male")
    )
    # The metrics files carry the screening thresholds, so a re-evaluated run
    # has to invalidate the caches too. Keeping one key for every cache in this
    # module is what stops a stale threshold outliving its model: the threshold
    # lookup used to be cached on the sex alone and served the old cut-off
    # until the process restarted.
    shared = tuple(
        ts(ARTIFACT_DIR / name) for name in ("metrics.json", "sex_models_metrics.json")
    )
    return per_sex + shared


@lru_cache(maxsize=2)
def load_pipeline(sex: str, version: tuple) -> tuple[object, Literal["sex", "pooled"]]:
    """The calibrated estimator for this sex, plus which model was served.

    Prefers the sex-specific artifact; when it is missing, serves the pooled
    estimator rather than failing, so a partially built artifact set still
    yields an answer. The source is returned so callers can disclose it instead
    of silently scoring with a different model than the profile's sex implies.
    """
    path = ARTIFACT_DIR / f"logistic_{sex}_calibrated.joblib"
    if path.exists():
        return joblib.load(path), "sex"
    return joblib.load(ARTIFACT_DIR / "logistic_calibrated.joblib"), "pooled"


@lru_cache(maxsize=2)
def _load_raw_logistic(
    sex: str, version: tuple
) -> tuple[object, Literal["sex", "pooled"]]:
    path = ARTIFACT_DIR / f"logistic_{sex}.joblib"
    if path.exists():
        return joblib.load(path), "sex"
    return joblib.load(ARTIFACT_DIR / "logistic.joblib"), "pooled"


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


@lru_cache(maxsize=2)
def reference_distribution(sex: str, version: tuple) -> dict:
    """Where this sex's predicted risks actually sit, from the held-out set.

    A probability on its own is close to meaningless to a reader: 15% sounds
    alarming until you know the population median. Returning the distribution
    lets the page place a profile among real survey respondents instead of
    asking anyone to interpret a bare number.
    """
    probs = np.load(ARTIFACT_DIR / f"logistic_{sex}_calibrated_test_prob.npy")
    percentiles = {
        str(q): float(np.percentile(probs, q)) for q in (5, 25, 50, 75, 90, 95, 99)
    }
    return {
        "n": int(probs.size),
        "median": float(np.median(probs)),
        "mean": float(probs.mean()),
        "percentiles": percentiles,
        "values": sorted(float(v) for v in probs),
    }


def percentile_of(probability: float, sex: str) -> float:
    """Share of held-out respondents of this sex with a lower predicted risk."""
    values = reference_distribution(sex, model_key())["values"]
    return 100.0 * float(np.searchsorted(values, probability) / len(values))


@lru_cache(maxsize=4)
def screening_threshold(sex: str, version: tuple) -> float:
    """The tuned screening cut-off for this sex.

    Read from the sex model's own artifact, because that is the model being
    scored. This took the pooled logistic's cut-off for both sexes until the
    sex models started publishing their own: the deployed probabilities sit on
    different scales per sex, so one shared number overshot the 80% sensitivity
    target for women and undershot it for men.

    Falls back to the pooled threshold when the sex artifact predates the
    per-sex operating points, and finally to 0.5, so a partially built artifact
    set still yields a usable answer.
    """
    sex_metrics = _operating_threshold(
        ARTIFACT_DIR / "sex_models_metrics.json", sex.capitalize()
    )
    if sex_metrics is not None:
        return sex_metrics
    pooled = _operating_threshold(ARTIFACT_DIR / "metrics.json", "logistic")
    return pooled if pooled is not None else 0.5


def _operating_point(path: Path, block_name: str) -> dict | None:
    """The target-sensitivity operating point inside one metrics block."""
    if not path.exists():
        return None
    block = json.loads(path.read_text()).get(block_name, {})
    point = block.get("operating_points", {}).get("target_sensitivity")
    return point if point and point.get("threshold") is not None else None


def _operating_threshold(path: Path, block_name: str) -> float | None:
    """The target-sensitivity cut-off inside one metrics block, if published."""
    point = _operating_point(path, block_name)
    return None if point is None else float(point["threshold"])


@lru_cache(maxsize=4)
def screening_cost(sex: str, version: tuple) -> tuple[float, float]:
    """What flagging at this sex's cut-off costs, per 1,000 screened.

    Returned so the page can state the trade rather than quote a constant: the
    figures were written into the copy from the pooled model, and stopped
    matching the threshold displayed beside them once the cut-off became
    per-sex. Falls back to the pooled point, then to zeros, which the page
    reads as "not published" rather than as a real operating point.
    """
    point = _operating_point(
        ARTIFACT_DIR / "sex_models_metrics.json", sex.capitalize()
    ) or _operating_point(ARTIFACT_DIR / "metrics.json", "logistic")
    if point is None:
        return 0.0, 0.0
    flagged = float(point.get("flagged_rate", 0.0)) * 1000.0
    return flagged, flagged * float(point.get("ppv", 0.0))


def predict(
    p: ProfileInput,
) -> tuple[float, Literal["sex", "pooled"]]:
    """Probability of elevated PHQ-9, plus which model produced it."""
    frame = profile_to_frame(p)
    pipe, source = load_pipeline(_sex(p), model_key())
    return float(pipe.predict_proba(frame)[0, 1]), source


@lru_cache(maxsize=2)
def _load_replicates(sex: str, version: tuple):
    """Replicate coefficient sets for the design-based interval, if built.

    Cached on the same artifact-mtime key as the models, so a retrain that
    rewrites the replicates invalidates this too. Returns None when the
    artifacts are absent — the probability is still served, just without an
    interval (see app/backend/artifacts.OPTIONAL_FILES).
    """
    from src.models.intervals import load

    return load(sex.capitalize())


def predict_interval(p: ProfileInput) -> dict | None:
    """Design-based interval for this profile, or None when unavailable.

    The replicate fits are stored as raw coefficients rather than models, so the
    profile is pushed through the deployed preprocessor here and scored against
    every replicate at once.
    """
    sex = _sex(p)
    loaded = _load_replicates(sex, model_key())
    if loaded is None:
        return None

    models, meta = loaded
    pipe, _ = _load_raw_logistic(sex, model_key())
    transformed = pipe.named_steps["pre"].transform(profile_to_frame(p))
    row = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(
        transformed
    )

    from src.models.intervals import interval_for

    probability, _ = predict(p)
    lo, hi = interval_for(models, row[0], probability)
    return {
        "lo": lo,
        "hi": hi,
        "method": meta["method"],
        "replicates": meta["n_replicates"],
    }


@lru_cache(maxsize=2)
def _load_explainer(sex: str, version: tuple):
    """Build the SHAP explainer once per sex.

    The background set is the sex-specific test split, so constructing the
    explainer means reading a parquet and running the full preprocessor over
    several thousand rows. That is identical for every request, so it is built
    once and cached alongside the feature names. The cache key carries the same
    artifact mtimes as the model caches, so retraining still invalidates it.
    """
    pipe, source = _load_raw_logistic(sex, version)
    pre = pipe.named_steps["pre"]
    background = pd.read_parquet(ARTIFACT_DIR / f"X_test_{sex}.parquet")
    encoded = pre.transform(background)
    # Handed a bare array, SHAP wraps it in a masker that silently subsamples
    # to 100 rows and warns about it on every cold start. For a linear model
    # the background only sets the baseline, so the subsample cost an exact
    # expected value (-2.6117 against -2.6340 for women) for no saving: the
    # explainer builds in the same time either way. Asking for the whole split
    # is what the docstring above describes.
    masker = shap.maskers.Independent(encoded, max_samples=encoded.shape[0])
    explainer = shap.LinearExplainer(pipe.named_steps["clf"], masker)
    return explainer, pre, pre.get_feature_names_out(), source


def _source_variable(encoded_name: str) -> str:
    """Map an encoded column back to the variable a reader recognises.

    One-hot encoding splits a categorical into one column per level, and SHAP
    attributes to each column separately. Reported raw, a profile that answered
    "Yes" shows a contribution for the *No* dummy as well — two rows for one
    question, often with the same sign, which reads as nonsense. Collapsing to
    the source variable gives the quantity a reader actually wants: how much
    this question moved the output.
    """
    label = encoded_name.split("__", 1)[-1]
    for column in _CAT_COLS:
        if label == column or label.startswith(f"{column}_"):
            return column
    return label


def explain(p: ProfileInput) -> tuple[list[dict], Literal["sex", "pooled"]]:
    """Per-variable log-odds contributions, plus which model explained them.

    The source is returned for the same reason ``load_pipeline`` returns one:
    the explainer has its own fallback to the pooled fit, and it can take it
    while the calibrated estimator does not. Reporting only the estimator's
    source let a response carry pooled contributions under model_source="sex".
    """
    explainer, pre, names, source = _load_explainer(_sex(p), model_key())
    frame = profile_to_frame(p)
    values = explainer.shap_values(pre.transform(frame))[0]

    # Sum the encoded columns belonging to each source variable. The model is
    # additive in log-odds, so the parts sum to the variable's total effect.
    totals: dict[str, float] = {}
    # strict: a length mismatch between the encoder's names and the SHAP
    # values means contributions would be dropped without a word.
    for name, value in zip(names, values, strict=True):
        variable = _source_variable(name)
        totals[variable] = totals.get(variable, 0.0) + float(value)

    ordered = sorted(totals.items(), key=lambda kv: -abs(kv[1]))
    return [
        {
            "feature": variable,
            "value": _display_value(variable, p, frame),
            "contribution": contribution,
        }
        for variable, contribution in ordered
    ], source


def _display_value(variable: str, profile: ProfileInput, frame: pd.DataFrame):
    """The profile's own value for a variable, for display beside its effect."""
    if hasattr(profile, variable):
        return getattr(profile, variable)
    if variable in frame.columns:
        value = frame[variable].iloc[0]
        return None if pd.isna(value) else value
    return None


def _explain_encoded(p: ProfileInput) -> list[dict]:
    """Unaggregated per-encoded-column contributions, kept for debugging."""
    explainer, pre, names, _ = _load_explainer(_sex(p), model_key())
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
