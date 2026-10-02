"""Export the deployed model so a browser can score a profile without the API.

Why
---
The API is a FastAPI container. On a free host it sleeps, and the first request
after that pays roughly a minute of cold start — which is the first thing a
reviewer following a link would meet. The deployed estimator, though, is two
calibrated logistic regressions totalling about 400 KB of joblib, and the
arithmetic behind a prediction is a standardise, a one-hot, a dot product and a
sigmoid. That runs anywhere.

So the model is exported to JSON and the explorer scores profiles locally and
instantly, while the API remains the reference implementation and keeps serving
everything that genuinely needs a server (the dataset surface, SHAP, the
reports). Nothing about the served model changes; this is a second path to the
same arithmetic.

The obvious risk is that the two paths drift and the page starts showing
numbers the model would not produce. That is why this writes a fixture of
profiles and their scikit-learn probabilities alongside the weights, and the
frontend test suite re-scores them in TypeScript and asserts agreement to
1e-10. A mismatch fails the frontend build.

What has to be reproduced exactly
---------------------------------
``CalibratedClassifierCV`` with ``cv=5`` is not one model. It is five
cross-fitted pairs — each a full preprocessing pipeline plus its own sigmoid —
and the prediction is their mean. Each fold has its own imputation medians,
scaler statistics and one-hot categories, because each was fitted on a
different four-fifths of the data. All five are exported.

scikit-learn's ``_SigmoidCalibration`` predicts ``1 / (1 + exp(a * d + b))``,
where ``d`` is the decision function. The sign convention is easy to get
backwards and produces plausible-looking probabilities when you do, so the
parity fixture is the thing that actually pins it.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.features.build_features import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    CONTINUOUS_COLS,
)
from src.models.train import ARTIFACT_DIR
from src.utils.paths import REPO_ROOT

SEXES = ("female", "male")
WEB_DIR = REPO_ROOT / "app" / "frontend" / "src" / "model"
N_PARITY_PROFILES = 200
RANDOM_STATE = 20261001


def _column_transformer_spec(pre) -> dict:
    """Imputation, scaling and one-hot metadata for one fitted preprocessor."""
    spec: dict = {"numeric": {}, "binary": {}, "categorical": {}}

    for name, transformer, columns in pre.transformers_:
        if name == "num":
            imputer = transformer.named_steps["impute"]
            scaler = transformer.named_steps["scale"]
            spec["numeric"] = {
                "columns": list(columns),
                "median": [float(v) for v in imputer.statistics_],
                "mean": [float(v) for v in scaler.mean_],
                "scale": [float(v) for v in scaler.scale_],
            }
        elif name == "bin":
            imputer = transformer.named_steps["impute"]
            spec["binary"] = {
                "columns": list(columns),
                "median": [float(v) for v in imputer.statistics_],
            }
        elif name == "cat":
            imputer = transformer.named_steps["impute"]
            encoder = transformer.named_steps["encode"]
            spec["categorical"] = {
                "columns": list(columns),
                # most_frequent statistics are the category strings themselves.
                "fill": [
                    None if v is None else str(v) for v in imputer.statistics_
                ],
                "categories": [[str(c) for c in cats] for cats in encoder.categories_],
                # drop="if_binary" removes the first category of any
                # two-category column and nothing else. Recording the resolved
                # indices rather than the rule keeps the browser from having to
                # re-derive it.
                "drop_idx": [
                    None if d is None else int(d)
                    for d in (
                        encoder.drop_idx_
                        if encoder.drop_idx_ is not None
                        else [None] * len(encoder.categories_)
                    )
                ],
            }
    return spec


def _fold_spec(calibrated_fold) -> dict:
    """One cross-fitted (pipeline, sigmoid) pair."""
    pipeline = calibrated_fold.estimator
    clf = pipeline.named_steps["clf"]
    sigmoid = calibrated_fold.calibrators[0]
    return {
        "preprocessor": _column_transformer_spec(pipeline.named_steps["pre"]),
        "coef": [float(v) for v in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
        # p = 1 / (1 + exp(a * decision + b)) — sklearn's own convention.
        "sigmoid_a": float(sigmoid.a_),
        "sigmoid_b": float(sigmoid.b_),
    }


def export_model(sex: str) -> dict:
    model = joblib.load(ARTIFACT_DIR / f"logistic_{sex}_calibrated.joblib")
    folds = [_fold_spec(f) for f in model.calibrated_classifiers_]
    return {
        "sex": sex.capitalize(),
        "note": (
            "Exported from the deployed CalibratedClassifierCV. The prediction "
            "is the mean of the folds' calibrated probabilities."
        ),
        "feature_order": {
            "continuous": list(CONTINUOUS_COLS),
            "binary": list(BINARY_COLS),
            "categorical": list(CATEGORICAL_COLS),
        },
        "folds": folds,
    }


def _random_profiles(sex: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Profiles drawn from the real held-out feature matrix.

    Random values over each column's range would mostly produce combinations
    that cannot occur, and parity on impossible inputs proves less than parity
    on the ones the page will actually produce. Sampling real rows, then
    blanking a few fields at random, also exercises the imputation path — which
    is where a reimplementation is most likely to diverge.
    """
    frame = pd.read_parquet(ARTIFACT_DIR / f"X_test_{sex}.parquet")
    rows = frame.sample(n=min(n, len(frame)), random_state=int(rng.integers(1e6)))
    rows = rows.reset_index(drop=True).copy()

    # Blank roughly one field in ten so missing values are covered.
    for column in rows.columns:
        mask = rng.random(len(rows)) < 0.1
        if mask.any():
            rows.loc[mask, column] = np.nan
    return rows


def build_parity_fixture() -> dict:
    """Profiles plus the probability scikit-learn gives them, for the TS tests."""
    rng = np.random.default_rng(RANDOM_STATE)
    cases = []
    for sex in SEXES:
        model = joblib.load(ARTIFACT_DIR / f"logistic_{sex}_calibrated.joblib")
        profiles = _random_profiles(sex, N_PARITY_PROFILES, rng)
        probabilities = model.predict_proba(profiles)[:, 1]
        for (_, row), probability in zip(profiles.iterrows(), probabilities, strict=True):
            cases.append(
                {
                    "sex": sex.capitalize(),
                    "features": {
                        key: (None if pd.isna(value) else
                              float(value) if isinstance(value, (int, float, np.floating, np.integer))
                              else str(value))
                        for key, value in row.items()
                    },
                    "expected": float(probability),
                }
            )
    return {
        "generated_by": "src/models/export_web.py",
        "tolerance": 1e-10,
        "n_cases": len(cases),
        "cases": cases,
    }


def build_profile_fixture() -> dict:
    """Whole profiles, as the API receives them, with the probability it returns.

    The feature-level fixture starts from the already-engineered matrix, so it
    cannot catch a mistake in the engineering itself — the MET-minute sum, the
    any-active flag, the condition count. These cases start where the form does
    and go through ``app.backend.inference``, which is the same path a real
    request takes, so the browser's port of those derivations is checked too.
    """
    from app.backend.inference import predict
    from app.backend.schemas import CONDITIONS, DEFAULTS, ProfileInput

    rng = np.random.default_rng(RANDOM_STATE + 1)
    categorical_choices = {
        "race_ethnicity": ["Non-Hispanic White", "Non-Hispanic Black", "Mexican American"],
        "education": ["Less than 9th grade", "High school graduate/GED", "College graduate or above"],
        "marital_status": ["Married", "Never married", "Widowed"],
        "told_trouble_sleeping": ["Yes", "No"],
        "daytime_sleepiness": ["Never", "Sometimes (2-4x/month)", "Often (5-15x/month)"],
        "snoring_frequency": ["Never", "Frequently (5+ nights/week)"],
        "snort_stop_breathing_frequency": ["Never", "Rarely (1-2 nights/week)"],
        "smoking_status": ["Not at all", "Every day"],
        "diabetes_status": ["Yes", "No"],
    }

    cases = []
    for _ in range(60):
        profile = dict(DEFAULTS)
        profile["sex"] = str(rng.choice(["Female", "Male"]))
        profile["age_years"] = float(rng.integers(20, 81))
        profile["sleep_hours"] = float(np.round(rng.uniform(3, 11), 1))
        profile["poverty_income_ratio"] = float(np.round(rng.uniform(0, 5), 2))
        profile["bmi"] = float(np.round(rng.uniform(16, 50), 1))
        profile["sedentary_minutes"] = float(rng.integers(0, 900))
        profile["waist_circumference"] = float(np.round(rng.uniform(60, 150), 1))
        profile["systolic_bp"] = float(np.round(rng.uniform(85, 190), 1))
        profile["diastolic_bp"] = float(np.round(rng.uniform(45, 110), 1))
        profile["drinking_frequency"] = float(rng.integers(0, 8))
        profile["drinks_per_day_when_drinking"] = float(rng.integers(0, 10))
        for key, choices in categorical_choices.items():
            profile[key] = str(rng.choice(choices))

        # Conditions and physical activity are where the derivations live.
        n_conditions = int(rng.integers(0, 5))
        profile["conditions"] = sorted(
            rng.choice(list(CONDITIONS), size=n_conditions, replace=False).tolist()
        )
        for domain in (
            "vigorous_work", "moderate_work", "walk_bicycle",
            "vigorous_recreation", "moderate_recreation",
        ):
            profile[f"pa_{domain}_days"] = int(rng.integers(0, 8))
            profile[f"pa_{domain}_minutes"] = int(rng.integers(0, 121))

        probability, _ = predict(ProfileInput(**profile))
        cases.append({"profile": profile, "expected": float(probability)})

    return {
        "generated_by": "src/models/export_web.py",
        "tolerance": 1e-10,
        "n_cases": len(cases),
        "cases": cases,
    }


def main() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)

    for sex in SEXES:
        spec = export_model(sex)
        path = WEB_DIR / f"{sex}.json"
        path.write_text(json.dumps(spec, separators=(",", ":")))
        print(f"{path.relative_to(REPO_ROOT)}  {path.stat().st_size / 1024:.1f} KB "
              f"({len(spec['folds'])} folds)")

    fixture = build_parity_fixture()
    fixture_path = WEB_DIR / "parity-fixture.json"
    fixture_path.write_text(json.dumps(fixture, separators=(",", ":")))
    print(f"{fixture_path.relative_to(REPO_ROOT)}  "
          f"{fixture_path.stat().st_size / 1024:.1f} KB "
          f"({fixture['n_cases']} cases, tolerance {fixture['tolerance']})")

    profiles = build_profile_fixture()
    profile_path = WEB_DIR / "profile-fixture.json"
    profile_path.write_text(json.dumps(profiles, separators=(",", ":")))
    print(f"{profile_path.relative_to(REPO_ROOT)}  "
          f"{profile_path.stat().st_size / 1024:.1f} KB "
          f"({profiles['n_cases']} whole profiles through the API path)")


if __name__ == "__main__":
    main()
