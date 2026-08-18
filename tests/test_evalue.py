"""Tests for E-value sensitivity analysis.

Anchored on the worked example from VanderWeele & Ding (2017), so the
implementation is checked against the published source rather than itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.evalue import (
    _evalue_from_rr,
    evalue,
    evalue_table,
    odds_to_risk_ratio,
)


def test_matches_published_worked_example():
    """VanderWeele & Ding 2017 report E = 7.26 for RR = 3.9."""
    assert _evalue_from_rr(3.9) == pytest.approx(7.26, abs=0.005)


def test_null_effect_gives_evalue_of_one():
    """No confounding is needed to explain away nothing."""
    assert _evalue_from_rr(1.0) == pytest.approx(1.0)


def test_protective_and_harmful_effects_are_symmetric():
    """RR and 1/RR describe the same effect size and must give the same E-value."""
    assert _evalue_from_rr(0.5) == pytest.approx(_evalue_from_rr(2.0))
    assert _evalue_from_rr(0.25) == pytest.approx(_evalue_from_rr(4.0))


def test_evalue_increases_with_effect_size():
    values = [_evalue_from_rr(rr) for rr in (1.2, 1.5, 2.0, 4.0, 8.0)]
    assert values == sorted(values)


def test_confidence_limit_evalue_is_never_larger_than_the_point():
    """The limit is closer to the null, so it needs less confounding."""
    result = evalue(3.44, 2.98, 3.97)
    assert result.limit <= result.point


def test_interval_crossing_the_null_gives_limit_evalue_of_one():
    """If the interval already includes the null, no confounding is required."""
    assert evalue(1.2, 0.9, 1.6).limit == pytest.approx(1.0)


def test_rare_outcome_skips_the_square_root_conversion():
    assert odds_to_risk_ratio(4.0, rare=True) == pytest.approx(4.0)
    assert odds_to_risk_ratio(4.0, rare=False) == pytest.approx(2.0)


def test_conversion_is_symmetric_for_protective_odds_ratios():
    assert odds_to_risk_ratio(0.25) == pytest.approx(0.5)


def test_table_covers_every_row():
    table = pd.DataFrame(
        {
            "term": ["a", "b"],
            "or": [3.44, 0.69],
            "ci_low": [2.98, 0.58],
            "ci_high": [3.97, 0.83],
        }
    )
    result = evalue_table(table)
    assert list(result["term"]) == ["a", "b"]
    assert (result["e_value_point"] >= 1).all()


def test_non_finite_input_does_not_raise():
    assert np.isnan(_evalue_from_rr(float("nan")))
    assert np.isnan(_evalue_from_rr(0.0))
