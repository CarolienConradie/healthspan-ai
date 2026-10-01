"""Harmonisation of the 2021-2023 cycle.

The risk here is not a crash. It is a crosswalk that quietly maps two different
measurements onto one column and lets a questionnaire redesign be reported as a
change in the population.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.crosswalk import (
    MARITAL_COLLAPSE,
    UNAVAILABLE_2021_2023,
    harmonise_marital_status,
    harmonise_sleep_hours,
    sleep_instrument_shift,
    transportable_features,
)


def test_six_categories_collapse_onto_the_three_nchs_uses():
    frame = pd.DataFrame(
        {
            "marital_status": [
                "Married",
                "Living with partner",
                "Widowed",
                "Divorced",
                "Separated",
                "Never married",
            ]
        }
    )
    out = harmonise_marital_status(frame)

    assert list(out) == [
        "Married or living with partner",
        "Married or living with partner",
        "Widowed, divorced or separated",
        "Widowed, divorced or separated",
        "Widowed, divorced or separated",
        "Never married",
    ]


def test_the_2021_column_fills_in_where_the_older_one_is_absent():
    """2021-2023 rows carry only the recode; they must survive harmonisation."""
    frame = pd.DataFrame(
        {
            "marital_status": [None, "Married"],
            "marital_status_2021_2023": ["Never married", None],
        }
    )
    out = harmonise_marital_status(frame)

    assert list(out) == ["Never married", "Married or living with partner"]


def test_an_unmapped_category_becomes_missing_not_its_own_level():
    """A stray label must not slip through and become a model feature."""
    frame = pd.DataFrame({"marital_status": ["Married", "Refused", "Civil union"]})
    out = harmonise_marital_status(frame)

    assert out.iloc[0] == "Married or living with partner"
    assert pd.isna(out.iloc[1]) and pd.isna(out.iloc[2])


def test_every_collapse_target_is_one_of_the_three():
    assert set(MARITAL_COLLAPSE.values()) == {
        "Married or living with partner",
        "Widowed, divorced or separated",
        "Never married",
    }


def test_sleep_crosswalk_fills_only_where_the_original_is_missing():
    frame = pd.DataFrame(
        {
            "sleep_hours": [7.0, None],
            "sleep_hours_2021_2023": [9.9, 6.5],
        }
    )
    out = harmonise_sleep_hours(frame)

    # The 2021 column must not overwrite an existing measurement.
    assert list(out) == [7.0, 6.5]


def test_sleep_instrument_shift_reports_the_gap_being_assumed_away():
    frame = pd.DataFrame(
        {
            "cycle": ["2013-2014"] * 4 + ["2021-2023"] * 4,
            "sleep_hours": [7.0, 7.0, 7.2, 7.2] + [None] * 4,
            "sleep_hours_2021_2023": [None] * 4 + [7.6, 7.6, 7.8, 7.8],
        }
    )
    shift = sleep_instrument_shift(frame)

    assert shift["mean_hours_2005_2020"] == pytest.approx(7.1)
    assert shift["mean_hours_2021_2023"] == pytest.approx(7.7)
    assert shift["shift_hours"] == pytest.approx(0.6)
    # The instruments must be named, so the number is never read as population change.
    assert "SLD010H" in shift["instrument_2005_2020"]
    assert "SLD012" in shift["instrument_2021_2023"]


def test_the_2017_2018_duplicate_cycle_is_excluded_from_the_shift():
    """It re-issues respondents already in 2017-2020 and would double-count."""
    frame = pd.DataFrame(
        {
            "cycle": ["2013-2014", "2017-2018", "2021-2023"],
            "sleep_hours": [7.0, 2.0, None],
            "sleep_hours_2021_2023": [None, None, 8.0],
        }
    )
    shift = sleep_instrument_shift(frame)

    # The 2.0 from the duplicate file must not drag the baseline down.
    assert shift["mean_hours_2005_2020"] == pytest.approx(7.0)


def test_transportable_features_drops_everything_with_no_counterpart():
    columns = ["age_years", "sleep_hours", "bmi", *UNAVAILABLE_2021_2023]
    kept = transportable_features(columns, include_sleep=False)

    assert kept == ["age_years", "bmi"]
    for column in UNAVAILABLE_2021_2023:
        assert column not in kept


def test_sleep_is_kept_only_when_the_assumption_is_opted_into():
    columns = ["age_years", "sleep_hours", "bmi"]

    assert "sleep_hours" in transportable_features(columns, include_sleep=True)
    assert "sleep_hours" not in transportable_features(columns, include_sleep=False)


def test_the_strongest_predictor_is_known_to_be_unrecoverable():
    """told_trouble_sleeping is the model's strongest feature and simply is not
    in the 2021-2023 release. If it ever leaves this list, something has either
    been found or been fabricated."""
    assert "told_trouble_sleeping" in UNAVAILABLE_2021_2023
