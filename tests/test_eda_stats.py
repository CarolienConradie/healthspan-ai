"""Tests for survey-weighted EDA and regression helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.eda import (
    add_bins,
    complete_case_outcome,
    weighted_mean,
    weighted_proportion,
)
from src.analysis.stats import or_table, weighted_logit

W = "sample_weight"


def make_df():
    # Two groups of 100 each; weights make group A dominant.
    return pd.DataFrame(
        {
            "phq_elevated": [1] * 40 + [0] * 60 + [1] * 20 + [0] * 80,
            "group": ["A"] * 100 + ["B"] * 100,
            W: [10.0] * 100 + [1.0] * 100,
            "x": list(range(200)),
        }
    )


def test_weighted_proportion_respects_weights():
    df = make_df()
    overall = weighted_proportion(df, "phq_elevated").iloc[0]
    # Weighted: A has weight 10 (40% elevated), B weight 1 (20% elevated)
    # overall = (40*10 + 20*1) / (100*10 + 100*1) = 420/1100 = 38.18%
    assert overall["estimate"] == pytest.approx(38.1818, abs=0.01)
    by_group = weighted_proportion(df, "phq_elevated", "group")
    assert by_group.loc["A", "estimate"] == pytest.approx(40.0)
    assert by_group.loc["B", "estimate"] == pytest.approx(20.0)


def test_weighted_proportion_restricted_to_nonnull_outcome():
    df = make_df()
    df.loc[0, "phq_elevated"] = np.nan
    df.loc[1, W] = 0.0
    overall = weighted_proportion(df, "phq_elevated").iloc[0]
    # Row 0 (NaN outcome) and row 1 (zero weight) dropped: 98 rows w=10, 100 rows w=1.
    assert overall["n"] == 198
    assert overall["weighted_n"] == pytest.approx(1080.0)


def test_weighted_mean():
    df = make_df()
    mean = weighted_mean(df, "x").iloc[0]["estimate"]
    # x = 0..99 (w10), 100..199 (w1): weighted mean = sum(w*x)/sum(w)
    expected = (10 * sum(range(100)) + 1 * sum(range(100, 200))) / 1100
    assert mean == pytest.approx(expected)


def test_add_bins_creates_categories():
    df = pd.DataFrame(
        {
            "age_years": [25.0, 45.0, 75.0],
            "sleep_hours": [5.0, 7.5, 9.5],
            "bmi": [17.0, 27.0, 40.0],
            "poverty_income_ratio": [0.5, 2.5, 4.5],
        }
    )
    out = add_bins(df)
    assert list(out["age_group"]) == ["20-29", "40-49", "70-80"]
    assert list(out["sleep_bin"]) == ["<6h", "7-8h", ">=9h"]
    assert list(out["bmi_bin"]) == ["Underweight", "Overweight", "Obese II+"]
    assert list(out["pir_bin"]) == ["<1.0", "2.0-2.99", ">=4.0"]


def test_complete_case_outcome_drops_missing():
    df = make_df()
    df.loc[[2, 3], "phq_elevated"] = np.nan
    out = complete_case_outcome(df)
    assert len(out) == 198


def test_weighted_logit_or_matches_expected_odds_ratio():
    df = make_df()
    # Unweighted OR for group B vs A = (20/80)/(40/60) = 0.375.
    result = weighted_logit(df, "phq_elevated ~ C(group)")
    tab = or_table(result)
    or_b = tab.loc["C(group)[T.B]", "or"]
    # With strong weights this is no longer exactly 0.375, but with these
    # balanced weights the pseudo-likelihood estimate should be close.
    assert 0.2 < or_b < 0.7


def test_or_table_shape():
    df = make_df()
    result = weighted_logit(df, "phq_elevated ~ x")
    tab = or_table(result)
    assert {"or", "ci_low", "ci_high", "pvalue"} <= set(tab.columns)
    assert tab["ci_low"].le(tab["or"]).all()
    assert tab["or"].le(tab["ci_high"]).all()


def test_weighted_proportion_interval_stays_a_proportion():
    """A percentage interval may not run below 0 or above 100.

    The interval is a Wald one, p +/- 1.96*se, which is unbounded. On the
    small cells the Explorer reaches — the high end of condition_count has
    single-digit denominators — that puts the lower limit under zero and
    publishes a negative prevalence. The design-based estimator beside it
    already clamps for exactly this reason (survey.taylor_proportion), so the
    naive path was the odd one out.
    """
    # Three respondents, none with the outcome bar one: enough se to push the
    # Wald limit past both ends of the scale.
    tiny = pd.DataFrame(
        {
            "phq_elevated": [1.0, 0.0, 0.0],
            "group": ["A"] * 3,
            W: [5000.0, 200.0, 200.0],
        }
    )
    table = weighted_proportion(tiny, "phq_elevated", "group")

    assert (table["ci_low"] >= 0).all(), f"negative lower limit: {table['ci_low'].tolist()}"
    assert (table["ci_high"] <= 100).all(), f"upper limit over 100: {table['ci_high'].tolist()}"
    # The point estimate is untouched; only the limits are bounded.
    assert 0 <= table["estimate"].iloc[0] <= 100
