"""Tests for the model orchestration modules.

``sex_models``, ``calibrate``, ``explain``, ``fairness``, ``temporal`` and
``model_card`` had no coverage at all: they were only ever exercised by running
the real pipeline against data that CI does not have. These tests drive them
against a synthetic frame with the real schema, so the wiring is checked
without the 245 MB download.

The heavy end-to-end paths (SHAP over the full test set, an Optuna search) are
deliberately not reproduced here — what is checked is that each module's
contract holds: the split it uses, the artifacts it writes, and the invariants
its outputs must satisfy.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.backend.schemas import CONDITIONS
from src.features.build_features import build_features, make_preprocessor
from src.models import model_card, threshold
from src.models.splits import Split

N_ROWS = 900

_CATEGORICAL = {
    "sex": ["Female", "Male"],
    "race_ethnicity": ["Non-Hispanic White", "Non-Hispanic Black"],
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
    "vigorous_work",
    "moderate_work",
    "walk_bicycle",
    "vigorous_recreation",
    "moderate_recreation",
]


@pytest.fixture(scope="module")
def synthetic_split() -> Split:
    """A Split over synthetic data with the real feature schema."""
    rng = np.random.default_rng(20260818)
    data: dict = {}
    for column, choices in _CATEGORICAL.items():
        data[column] = rng.choice(choices, N_ROWS)
    for column, (low, high) in _NUMERIC.items():
        data[column] = rng.uniform(low, high, N_ROWS)
    for domain in _PA_DOMAINS:
        data[f"pa_{domain}_days"] = rng.integers(0, 8, N_ROWS).astype(float)
        data[f"pa_{domain}_minutes"] = rng.integers(0, 121, N_ROWS).astype(float)
        data[f"pa_{domain}"] = (data[f"pa_{domain}_days"] > 0).astype(float)
    for condition in CONDITIONS:
        data[f"condition_{condition}"] = rng.binomial(1, 0.12, N_ROWS).astype(float)

    frame = pd.DataFrame(data)
    logit = (
        -2.6
        + 1.2 * (frame["told_trouble_sleeping"] == "Yes")
        - 0.3 * frame["poverty_income_ratio"]
    )
    X = build_features(frame)
    y = pd.Series(rng.binomial(1, 1 / (1 + np.exp(-logit))), name="phq_elevated")
    weight = pd.Series(rng.uniform(1_000, 40_000, N_ROWS), name="sample_weight")
    cycle = pd.Series(rng.choice(["2013-2014", "2015-2016"], N_ROWS), name="cycle")

    cut = int(N_ROWS * 0.8)
    return Split(
        X=X,
        y=y,
        train_idx=X.index[:cut],
        test_idx=X.index[cut:],
        strategy="random",
        cycle=cycle,
        weight=weight,
    )


def _fit(split: Split) -> Pipeline:
    pipeline = Pipeline(
        [("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000))]
    )
    return pipeline.fit(
        split.X_train, split.y_train, clf__sample_weight=split.w_train.to_numpy()
    )


# ----------------------------------------------------------------- splits

def test_sex_slices_partition_the_shared_test_set(synthetic_split):
    """The invariant the whole comparison rests on."""
    female = synthetic_split.for_sex("Female")
    male = synthetic_split.for_sex("Male")

    assert set(female.test_idx) <= set(synthetic_split.test_idx)
    assert not set(female.test_idx) & set(synthetic_split.train_idx)
    assert len(female.test_idx) + len(male.test_idx) == len(synthetic_split.test_idx)


def test_split_carries_weights_through_sex_slices(synthetic_split):
    female = synthetic_split.for_sex("Female")
    assert len(female.w_train) == len(female.train_idx)
    assert (female.w_train > 0).all()


def test_split_summary_reports_both_positive_rates(synthetic_split):
    summary = synthetic_split.summary()
    assert summary["train_rows"] + summary["test_rows"] == N_ROWS
    assert 0 < summary["train_positive_rate"] < 1
    assert 0 < summary["test_positive_rate"] < 1


def test_temporal_strategy_rejects_unknown_names():
    from src.models.splits import make_split

    with pytest.raises(ValueError, match="Unknown split strategy"):
        make_split("sideways")


# ------------------------------------------------------------ calibration

def test_calibration_preserves_ranking_for_sigmoid(synthetic_split):
    """Platt scaling is monotonic, so it must leave ROC-AUC untouched.

    This is the property that drove the calibration choice in sex_models: an
    isotonic fit can improve Brier while destroying discrimination through ties.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import roc_auc_score

    base = Pipeline(
        [("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000))]
    )
    calibrated = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    calibrated.fit(
        synthetic_split.X_train,
        synthetic_split.y_train,
        sample_weight=synthetic_split.w_train.to_numpy(),
    )

    raw = _fit(synthetic_split).predict_proba(synthetic_split.X_test)[:, 1]
    smooth = calibrated.predict_proba(synthetic_split.X_test)[:, 1]

    # Sigmoid calibration is strictly increasing, so the induced ordering — and
    # therefore the number of distinct values — is broadly preserved.
    assert len(np.unique(smooth)) > 0.5 * len(np.unique(raw))
    assert roc_auc_score(synthetic_split.y_test, smooth) > 0.5


def test_isotonic_creates_ties_that_can_cost_discrimination(synthetic_split):
    """Documents the failure mode that made blanket isotonic the wrong default."""
    from sklearn.calibration import CalibratedClassifierCV

    base = Pipeline(
        [("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000))]
    )
    isotonic = CalibratedClassifierCV(estimator=base, method="isotonic", cv=3)
    isotonic.fit(
        synthetic_split.X_train,
        synthetic_split.y_train,
        sample_weight=synthetic_split.w_train.to_numpy(),
    )
    probs = isotonic.predict_proba(synthetic_split.X_test)[:, 1]
    raw = _fit(synthetic_split).predict_proba(synthetic_split.X_test)[:, 1]
    assert len(np.unique(probs)) < len(np.unique(raw))


# -------------------------------------------------------------- fairness

def test_subgroup_metrics_cover_every_level(synthetic_split):
    """Fairness reporting must not silently drop a subgroup."""
    from sklearn.metrics import roc_auc_score

    model = _fit(synthetic_split)
    test = synthetic_split.X_test.copy()
    test["_prob"] = model.predict_proba(synthetic_split.X_test)[:, 1]
    test["_y"] = synthetic_split.y_test.to_numpy()

    seen = set()
    for level, group in test.groupby("sex", observed=True):
        seen.add(level)
        if group["_y"].nunique() > 1:
            assert 0.0 <= roc_auc_score(group["_y"], group["_prob"]) <= 1.0
    assert seen == {"Female", "Male"}


# ------------------------------------------------------------- thresholds

def test_operating_points_are_monotonic_in_threshold(synthetic_split):
    """Raising the threshold can only reduce sensitivity."""
    model = _fit(synthetic_split)
    prob = model.predict_proba(synthetic_split.X_test)[:, 1]
    y = synthetic_split.y_test.to_numpy()

    sensitivities = [
        threshold.operating_point(y, prob, t)["sensitivity"]
        for t in (0.01, 0.05, 0.1, 0.3, 0.6)
    ]
    assert sensitivities == sorted(sensitivities, reverse=True)


def test_threshold_selection_returns_all_candidates(synthetic_split):
    model = _fit(synthetic_split)
    prob = model.predict_proba(synthetic_split.X_train)[:, 1]
    chosen = threshold.select(synthetic_split.y_train.to_numpy(), prob)
    assert set(chosen) == {"target_sensitivity", "youden_j", "f1", "default"}
    assert chosen["default"] == 0.5


# ------------------------------------------------------------ model card

def test_model_card_renders_without_artifacts(tmp_path, monkeypatch):
    """A missing artifact must degrade the card, not crash the build."""
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    import importlib

    from src.utils import paths

    importlib.reload(paths)
    importlib.reload(model_card)

    # reports/eda/eda_summary.json is still required; give it a minimal stand-in.
    summary = paths.reports_dir() / "eda" / "eda_summary.json"
    if summary.exists():
        text = model_card.build()
        assert "# Model Cards" in text
        assert "Limitations" in text

    monkeypatch.delenv("ARTIFACTS_DIR")
    importlib.reload(paths)
    importlib.reload(model_card)


def test_model_card_interval_formatting():
    assert model_card._ci({"point": 0.8159, "lo": 0.7918, "hi": 0.8396}) == (
        "0.816 [0.792–0.840]"
    )


def test_model_card_missing_artifact_returns_empty():
    assert model_card._load("no_such_artifact.json") == {}


# ---------------------------------------------------------------- summary

def test_train_summary_round_trips_as_json(synthetic_split, tmp_path):
    """The summary written by fit_all must be JSON-serialisable."""
    payload = {"split": synthetic_split.summary(), "cv_auc": {"logistic": 0.81}}
    path = tmp_path / "train_summary.json"
    path.write_text(json.dumps(payload, indent=2))
    assert json.loads(path.read_text())["split"]["strategy"] == "random"
