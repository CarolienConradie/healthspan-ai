"""Tests for multiple imputation and Rubin's rules.

Rubin's pooling is checked against hand-computed arithmetic; the imputer is
checked for the properties that make MI meaningful — that the draws actually
differ, and that between-imputation variance widens the interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.imputation import impute, missingness, pool


def test_pool_matches_hand_computed_rubin():
    """Q = [1, 2, 3], U = 0.25 each.

    Qbar = 2; Ubar = 0.25; B = 1.0; T = 0.25 + (1 + 1/3) * 1.0 = 1.58333.
    """
    estimates = [pd.Series({"x": v}) for v in (1.0, 2.0, 3.0)]
    variances = [pd.Series({"x": 0.25})] * 3
    pooled = pool(estimates, variances)
    assert pooled.loc["x", "estimate"] == pytest.approx(2.0)
    assert pooled.loc["x", "se"] == pytest.approx(np.sqrt(0.25 + (4 / 3) * 1.0))


def test_identical_imputations_carry_no_extra_uncertainty():
    """With no between-imputation variance the SE is just sqrt(Ubar)."""
    estimates = [pd.Series({"x": 2.0})] * 3
    variances = [pd.Series({"x": 0.25})] * 3
    pooled = pool(estimates, variances)
    assert pooled.loc["x", "se"] == pytest.approx(0.5)
    assert pooled.loc["x", "fraction_missing_info"] == pytest.approx(0.0)


def test_between_imputation_variance_widens_the_interval():
    variances = [pd.Series({"x": 0.25})] * 3
    tight = pool([pd.Series({"x": 2.0})] * 3, variances)
    spread = pool([pd.Series({"x": v}) for v in (1.0, 2.0, 3.0)], variances)
    assert spread.loc["x", "se"] > tight.loc["x", "se"]
    assert spread.loc["x", "fraction_missing_info"] > 0


def test_imputations_differ_from_one_another():
    """Identical draws would collapse the between-imputation variance to zero."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=200),
            "b": rng.normal(size=200),
        }
    )
    frame.loc[frame.index[:60], "a"] = np.nan

    completed = impute(frame, ["a", "b"], n_imputations=3)
    assert all(f["a"].notna().all() for f in completed)
    assert not np.allclose(completed[0]["a"], completed[1]["a"])


def test_imputation_leaves_observed_values_untouched():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    frame.loc[frame.index[:30], "a"] = np.nan
    observed = frame["a"].notna()

    completed = impute(frame, ["a", "b"], n_imputations=2)[0]
    np.testing.assert_allclose(
        completed.loc[observed, "a"].to_numpy(), frame.loc[observed, "a"].to_numpy()
    )


def test_missingness_reports_percentages_descending():
    frame = pd.DataFrame({"a": [1.0, None, None], "b": [1.0, 2.0, None]})
    result = missingness(frame, ["a", "b"])
    assert result.iloc[0].name == "a"
    assert result.loc["a", "percent_missing"] == pytest.approx(66.67, abs=0.01)
