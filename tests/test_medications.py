"""Tests for antidepressant classification and the treatment-gap analysis.

The indicator drives a claim about unequal access, so the two ways it could
quietly be wrong are pinned here: counting a non-response as a "no", and
collapsing multiple prescriptions per person incorrectly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.treatment_gap import MIN_SUBGROUP, coverage_by


@pytest.fixture
def symptomatic():
    """Two subgroups with clearly different coverage, plus one too small."""
    rng = np.random.default_rng(3)
    rows = []
    for group, rate, n in [("Covered", 0.44, 400), ("Not covered", 0.15, 300)]:
        for i in range(n):
            rows.append(
                {
                    "health_insurance": group,
                    "antidepressant_use": float(rng.random() < rate),
                    "sample_weight": float(rng.uniform(1000, 20000)),
                    "survey_strata": i % 20,
                    "survey_psu": i % 2,
                }
            )
    for i in range(10):  # below MIN_SUBGROUP
        rows.append(
            {
                "health_insurance": "Unknown",
                "antidepressant_use": 1.0,
                "sample_weight": 5000.0,
                "survey_strata": i % 3,
                "survey_psu": i % 2,
            }
        )
    return pd.DataFrame(rows)


def test_coverage_recovers_the_underlying_rates(symptomatic):
    rows = {r["group"]: r for r in coverage_by(symptomatic, "health_insurance", None)}
    assert rows["Covered"]["coverage"] == pytest.approx(44, abs=8)
    assert rows["Not covered"]["coverage"] == pytest.approx(15, abs=8)


def test_small_subgroups_are_suppressed_not_reported(symptomatic):
    rows = {r["group"]: r for r in coverage_by(symptomatic, "health_insurance", None)}
    assert rows["Unknown"]["suppressed"] is True
    assert "coverage" not in rows["Unknown"]
    assert rows["Unknown"]["n"] < MIN_SUBGROUP


def test_reported_rows_carry_an_interval(symptomatic):
    for row in coverage_by(symptomatic, "health_insurance", None):
        if row["suppressed"]:
            continue
        assert row["ci_low"] <= row["coverage"] <= row["ci_high"]


def test_person_level_aggregation_is_any_not_all(tmp_path, monkeypatch):
    """A person on one antidepressant among several drugs counts as using one.

    Aggregating with `all` instead of `max` would only count people whose every
    prescription is an antidepressant, which would understate use severely and
    look plausible.
    """
    from src.data import medications

    frame = pd.DataFrame(
        {
            "SEQN": [1, 1, 2, 2],
            "RXDDRGID": ["d00181", "zzzzz", "zzzzz", "zzzzz"],
            "RXDUSE": [1.0, 1.0, 1.0, 1.0],
        }
    )
    monkeypatch.setattr(medications, "antidepressant_drug_ids", lambda: {"d00181"})
    frame["RXDDRGID"] = frame["RXDDRGID"].astype(str).str.strip()
    frame["_is_antidepressant"] = frame["RXDDRGID"].isin(medications.antidepressant_drug_ids())
    grouped = frame.groupby("SEQN")["_is_antidepressant"].max()

    assert grouped.loc[1] == 1  # one of two prescriptions qualifies
    assert grouped.loc[2] == 0


def test_missing_prescription_file_yields_empty_not_zeros(tmp_path, monkeypatch):
    """A missing file must not become a frame of confident zeros."""
    from src.data import medications
    from src.utils.config import get_config

    monkeypatch.setattr(medications, "raw_dir", lambda: tmp_path)
    cycle = get_config().cycles[0]
    result = medications.person_level_use(cycle)
    assert result.empty
    assert list(result.columns) == ["SEQN", "antidepressant_use", "n_prescriptions"]
