"""End-to-end smoke test of the modelling pipeline on a synthetic fixture.

CI has no NHANES data — the raw files are hundreds of megabytes and are not
committed — so before this existed a green build proved only that the code
imported and the unit tests passed. Nothing exercised the actual train ->
threshold -> evaluate path, which is where the substantive bugs were.

This builds a small synthetic frame with the same schema and the same class
imbalance, then runs the real pipeline functions over it. It asserts the
properties that must hold for any dataset rather than any specific numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from app.backend.schemas import CONDITIONS as _CONDITIONS
from src.features.build_features import build_features, make_preprocessor
from src.models import threshold
from src.models.uncertainty import bootstrap_ci, delong_test

N_ROWS = 1200
POSITIVE_RATE = 0.09

_CATEGORICAL = {
    "sex": ["Female", "Male"],
    "race_ethnicity": ["Non-Hispanic White", "Non-Hispanic Black", "Other Hispanic"],
    "education": ["High school graduate/GED", "College graduate or above"],
    "marital_status": ["Married", "Never married"],
    "snoring_frequency": ["Never", "Frequently (5+ nights/week)"],
    "snort_stop_breathing_frequency": ["Never", "Rarely (1-2 nights/week)"],
    "told_trouble_sleeping": ["No", "Yes"],
    "daytime_sleepiness": ["Never", "Often (5-15x/month)"],
    "smoking_status": ["Not at all", "Every day"],
    "diabetes_status": ["No", "Yes"],
}
_NUMERIC = {
    "age_years": (20, 80),
    "sleep_hours": (3, 11),
    "sedentary_minutes": (0, 900),
    "drinking_frequency": (0, 10),
    "drinks_per_day_when_drinking": (0, 8),
    "bmi": (16, 55),
    "waist_circumference": (60, 150),
    "systolic_bp": (90, 180),
    "diastolic_bp": (50, 110),
    "poverty_income_ratio": (0, 5),
}
_PA_DOMAINS = [
    "vigorous_work", "moderate_work", "walk_bicycle",
    "vigorous_recreation", "moderate_recreation",
]
# _CONDITIONS is imported from the schema rather than hard-coded: the feature
# builder expects every condition column, so a partial list breaks the fixture.


@pytest.fixture(scope="module")
def synthetic():
    """A frame matching the real schema, with signal and realistic imbalance."""
    rng = np.random.default_rng(20260818)
    data: dict = {}
    for col, choices in _CATEGORICAL.items():
        data[col] = rng.choice(choices, N_ROWS)
    for col, (lo, hi) in _NUMERIC.items():
        data[col] = rng.uniform(lo, hi, N_ROWS)
    for domain in _PA_DOMAINS:
        data[f"pa_{domain}_days"] = rng.integers(0, 8, N_ROWS).astype(float)
        data[f"pa_{domain}_minutes"] = rng.integers(0, 121, N_ROWS).astype(float)
        data[f"pa_{domain}"] = (data[f"pa_{domain}_days"] > 0).astype(float)
    for condition in _CONDITIONS:
        data[f"condition_{condition}"] = rng.binomial(1, 0.12, N_ROWS).astype(float)

    frame = pd.DataFrame(data)

    # Build an outcome that genuinely depends on the features, so a model can
    # learn something and AUC is meaningfully above chance.
    logit = (
        -2.9
        + 1.1 * (frame["told_trouble_sleeping"] == "Yes")
        - 0.35 * frame["poverty_income_ratio"]
        + 0.18 * (frame["sleep_hours"] - 7).abs()
    )
    y = pd.Series(rng.binomial(1, 1 / (1 + np.exp(-logit))), name="phq_elevated")
    weight = pd.Series(rng.uniform(1000, 40000, N_ROWS), name="sample_weight")
    return build_features(frame), y, weight


def _fit(X, y, w):
    pipeline = Pipeline(
        [("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000))]
    )
    return pipeline.fit(X, y, clf__sample_weight=w.to_numpy())


def test_pipeline_trains_and_beats_chance(synthetic):
    X, y, w = synthetic
    split = int(len(X) * 0.8)
    model = _fit(X.iloc[:split], y.iloc[:split], w.iloc[:split])
    prob = model.predict_proba(X.iloc[split:])[:, 1]
    assert roc_auc_score(y.iloc[split:], prob) > 0.6


def test_survey_weights_reach_the_estimator(synthetic):
    """Weighted and unweighted fits must differ, or the weights are being dropped."""
    X, y, w = synthetic
    extreme = pd.Series(np.where(X["sex"] == "Female", 50_000.0, 500.0), index=X.index)
    weighted = _fit(X, y, extreme).predict_proba(X)[:, 1]
    unweighted = _fit(X, y, pd.Series(np.ones(len(X)), index=X.index)).predict_proba(X)[:, 1]
    assert not np.allclose(weighted, unweighted)


def test_tuned_threshold_beats_default_recall(synthetic):
    """The core Phase 3 fix, exercised end to end on fresh data."""
    X, y, w = synthetic
    split = int(len(X) * 0.8)
    model = _fit(X.iloc[:split], y.iloc[:split], w.iloc[:split])

    train_prob = model.predict_proba(X.iloc[:split])[:, 1]
    test_prob = model.predict_proba(X.iloc[split:])[:, 1]
    y_test = y.iloc[split:].to_numpy()

    chosen = threshold.select(y.iloc[:split].to_numpy(), train_prob)
    tuned = threshold.operating_point(y_test, test_prob, chosen["target_sensitivity"])
    default = threshold.operating_point(y_test, test_prob, 0.5)

    assert tuned["sensitivity"] > default["sensitivity"]
    assert chosen["target_sensitivity"] < 0.5


def test_uncertainty_outputs_are_wellformed(synthetic):
    X, y, w = synthetic
    model = _fit(X, y, w)
    prob = model.predict_proba(X)[:, 1]

    ci = bootstrap_ci(y.to_numpy(), prob, roc_auc_score, n_boot=80)
    assert ci["lo"] <= ci["point"] <= ci["hi"]

    comparison = delong_test(y.to_numpy(), prob, prob)
    assert comparison["p_value"] == pytest.approx(1.0)
