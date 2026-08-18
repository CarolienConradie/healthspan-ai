"""Tests for the factor ranking.

The ranking makes a claim about which findings are believable, so the ordering
logic and the unit rescaling both need pinning: a per-minute coefficient
presented as a per-hour one is an easy and invisible way to overstate an effect
by a factor of sixty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.ranking import (
    FACTORS,
    RESCALE,
    _effect_magnitude,
    build_ranking,
    category_summary,
)


@pytest.fixture
def tables():
    """Adjusted-model tables containing a spread of effect sizes."""
    rows = [
        ("C(told_trouble_sleeping)[T.Yes]", 3.44, 2.98, 3.97, 1e-80),
        ("C(education)[T.College graduate or above]", 0.53, 0.42, 0.66, 1e-8),
        ("pa_any_active", 0.69, 0.61, 0.79, 1e-8),
        ("poverty_income_ratio", 0.84, 0.81, 0.88, 1e-17),
        ("sedentary_minutes", 1.0007, 1.0003, 1.0011, 1e-5),
        ("bmi", 1.013, 1.006, 1.020, 1e-4),
    ]
    frame = pd.DataFrame(rows, columns=["term", "or", "ci_low", "ci_high", "pvalue"])
    return {"Female": frame, "Male": frame.copy()}


def test_ranks_by_effect_magnitude(tables):
    ranking = build_ranking(tables)
    assert ranking.iloc[0]["label"] == "Diagnosed sleep problem"
    assert list(ranking["magnitude"]) == sorted(ranking["magnitude"], reverse=True)
    assert list(ranking["rank"]) == list(range(1, len(ranking) + 1))


def test_protective_and_harmful_effects_rank_symmetrically():
    """OR 0.5 and OR 2.0 are the same effect size and must rank together."""
    assert _effect_magnitude(0.5) == pytest.approx(_effect_magnitude(2.0))


def test_per_minute_coefficients_are_rescaled_by_exponentiation(tables):
    """Rescaling an odds ratio to a bigger step is a power, not a product.

    Multiplying instead would turn OR 1.0007 per minute into 0.042 per hour,
    which is nonsense, and the error would be invisible in the rendered bar.
    """
    ranking = build_ranking(tables)
    sitting = ranking[ranking["term"] == "sedentary_minutes"].iloc[0]
    expected = 1.0007 ** RESCALE["sedentary_minutes"]
    assert sitting["female"]["or"] == pytest.approx(round(expected, 3))
    assert 1.0 < sitting["female"]["or"] < 1.2


def test_every_factor_carries_an_evalue(tables):
    ranking = build_ranking(tables)
    assert (ranking["min_e_value"] >= 1.0).all()
    for _, row in ranking.iterrows():
        assert "e_value" in row["female"]


def test_larger_effects_are_harder_to_explain_away(tables):
    """E-value must rise with effect size, or the fragility column is wrong."""
    ranking = build_ranking(tables).set_index("term")
    strong = ranking.loc["C(told_trouble_sleeping)[T.Yes]", "min_e_value"]
    weak = ranking.loc["bmi", "min_e_value"]
    assert strong > weak


def test_missing_terms_are_skipped_not_invented(tables):
    """A model without a term must omit it rather than fabricate a row."""
    trimmed = {
        sex: frame[frame["term"] != "pa_any_active"] for sex, frame in tables.items()
    }
    ranking = build_ranking(trimmed)
    assert "pa_any_active" not in set(ranking["term"])


def test_category_summary_covers_present_categories(tables):
    summary = category_summary(build_ranking(tables))
    assert set(summary) <= {"structural", "behavioural", "clinical"}
    for stats in summary.values():
        assert stats["n_factors"] >= 1
        assert stats["max_magnitude"] >= stats["mean_magnitude"]


def test_every_declared_factor_has_a_category_and_note():
    for term, (label, category, note) in FACTORS.items():
        assert label and note, term
        assert category in {"structural", "behavioural", "clinical"}, term


def test_magnitude_is_finite_for_all_entries(tables):
    ranking = build_ranking(tables)
    assert np.isfinite(ranking["magnitude"]).all()
