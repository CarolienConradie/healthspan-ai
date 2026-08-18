"""Tests for the feature builder and ML helpers (synthetic data only, fast)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    CONTINUOUS_COLS,
    TARGET,
    build_features,
    make_preprocessor,
)
from src.models.evaluate import _metrics


def _synthetic(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "SEQN": range(n),
            "cycle": ["J"] * n,
            "sample_weight": rng.uniform(1, 5, n),
            "survey_psu": rng.integers(1, 4, n),
            "survey_strata": rng.integers(1, 50, n),
            "phq_score": rng.integers(0, 27, n),
            "phq_valid_items": 9,
            "phq_elevated": rng.integers(0, 2, n).astype(float),
            "sleep_hours_weekend": rng.uniform(4, 10, n),
        }
    )
    for col in CONTINUOUS_COLS:
        if col not in df:
            df[col] = rng.normal(0, 1, n)
    for col in CATEGORICAL_COLS:
        df[col] = rng.choice(["A", "B", "C"], n)
    for col in BINARY_COLS:
        df[col] = rng.integers(0, 2, n).astype(float)
    df["pa_vigorous_recreation"] = [1.0] * 100 + [0.0] * 100
    df["pa_vigorous_recreation_days"] = [3.0] * 200
    df["pa_vigorous_recreation_minutes"] = [30.0] * 200
    return df


def test_build_features_excludes_leakage_columns():
    X = build_features(_synthetic())
    assert TARGET not in X.columns
    for col in ["SEQN", "cycle", "sample_weight", "survey_psu", "survey_strata",
                "phq_score", "phq_valid_items", "sleep_hours_weekend"]:
        assert col not in X.columns


def test_build_features_derives_pa_met_minutes():
    X = build_features(_synthetic())
    # 3 days/week x 30 min/day x MET 8 = 720 MET-min/week for the active half.
    assert X.loc[:99, "pa_total_met_min"].eq(720.0).all()
    assert X.loc[100:, "pa_total_met_min"].eq(0.0).all()
    assert X["pa_any_active"].eq([1.0] * 100 + [0.0] * 100).all()


def test_condition_count_sums_flags():
    X = build_features(_synthetic())
    expected = X[[c for c in BINARY_COLS if c.startswith("condition_")]].sum(axis=1)
    assert X["condition_count"].equals(expected)


def test_preprocessor_produces_features():
    pre = make_preprocessor()
    X = build_features(_synthetic())
    Xp = pre.fit_transform(X)
    assert Xp.shape[0] == len(X)
    assert len(pre.get_feature_names_out()) == Xp.shape[1]


def test_metrics_perfect_and_worst():
    """Ranking metrics now carry bootstrap intervals around the point estimate."""
    y = np.array([0, 0, 1, 1])
    perfect = _metrics(y, y.astype(float))
    assert perfect["roc_auc"]["point"] == pytest.approx(1.0)
    assert perfect["brier"]["point"] == pytest.approx(0.0)
    worst = _metrics(y, 1 - y.astype(float))
    assert worst["roc_auc"]["point"] == pytest.approx(0.0)
