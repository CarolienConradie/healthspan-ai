"""Hermetic regression test for the explorer cache key (B-01).

Explorer output is a function of both the processed dataset and the pipeline
config: ``_prepare`` sets the PHQ-9 outcome / PA / condition fields to NaN for
dataset-only cycles, and which cycles are dataset-only is a config decision.
The cache therefore has to key on the config as well as the dataset.
``explorer_by_sex`` used to pass only the dataset mtime, so a config change
that redistributed dataset-only cycles was invisible until a process restart.

The test points ``processed_dataset`` / ``config_path`` at temp files so it
exercises the real mtime-based invalidation path with no real data or model
artifacts required.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.backend import explorer_data
from src.utils import config as config_mod
from src.utils.config import reset_config

# Same keys the backend reads out of pipeline.yaml.

PIPELINE_TEMPLATE = """\
cycles:
  - label: "2005-2006"
    year: 2005
    suffix: D
  - label: "2021-2023"
    year: 2021
    suffix: L
components:
  demographic: "DEMO"
component_cycles:
  demographic: null
base_url: "https://wwwn.cdc.gov/Nchs/Nhanes/{}"
pooled_weight_basis: "analytic-duration"
survey_design:
  stratum: "SDMVSTRA"
  psu: "SDMVPSU"
dataset_only_cycles: []
"""

VARIABLES = """\
variables: []
phq_items: []
"""


def _frame() -> pd.DataFrame:
    """Six rows across two cycles; only cycle A rows are ever elevated."""
    frame = pd.DataFrame(
        {
            "cycle": ["2005-2006", "2005-2006", "2005-2006", "2005-2006",
                      "2021-2023", "2021-2023"],
            "sex": ["Female", "Female", "Male", "Male", "Female", "Male"],
            "phq_elevated": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            "sample_weight": [1.0] * 6,
            "survey_psu": [1, 1, 2, 2, 3, 3],
            "survey_strata": ["S1", "S1", "S1", "S1", "S2", "S2"],
            "age_years": [35.0, 45.0, 55.0, 30.0, 40.0, 50.0],
            "sleep_hours": [7.0, 6.0, 8.0, 7.5, 6.5, 8.5],
            "bmi": [24.0, 27.0, 30.0, 22.0, 28.0, 26.0],
            "poverty_income_ratio": [2.0, 1.0, 3.0, 4.0, 0.5, 2.5],
        }
    )
    rng = np.random.default_rng(7)
    for condition in ("0", "1", "2"):
        frame[f"condition_{condition}"] = 1.0
    for column, levels in (
        ("race_ethnicity", ["Non-Hispanic White", "Non-Hispanic Black",
                            "Mexican American", "Other Hispanic"]),
        ("education", ["College graduate or above", "Some college or AA degree",
                       "High school graduate/GED", "Less than 9th grade"]),
        ("marital_status", ["Married", "Never married", "Divorced", "Widowed"]),
        ("snoring_frequency", ["Never", "Rarely (1-2 nights/week)",
                               "Occasionally (3-4 nights/week)",
                               "Frequently (5+ nights/week)"]),
        ("snort_stop_breathing_frequency", ["Never", "Rarely (1-2 nights/week)",
                                            "Occasionally (3-4 nights/week)",
                                            "Frequently (5+ nights/week)"]),
        ("told_trouble_sleeping", ["Yes", "No"]),
        ("daytime_sleepiness", ["Never", "Rarely (1x/month)",
                                "Sometimes (2-4x/month)", "Often (5-15x/month)"]),
        ("smoking_status", ["Not at all", "Every day", "Some days"]),
        ("drinking_frequency", ["0", "1", "2", "3", "4", "5"]),
        ("diabetes_status", ["Yes", "No"]),
        ("health_insurance", ["Covered", "Not covered"]),
        ("labor_force_status", ["Working at a job or business",
                                "Looking for work",
                                "Not working at a job or business"]),
    ):
        frame[column] = rng.choice(levels, len(frame))
    return frame


def _analytic_cycles(records: list[dict]) -> set[str]:
    """Distinct cycle rows in the all-sex analytic view."""
    rows = [r for r in records if r["grouping"] == "cycle" and r["sex"] == "All"]
    return {str(r["value"]) for r in rows}


def _run() -> list[dict]:
    # Load through the patched temp files rather than any cached real config.
    reset_config()
    return explorer_data.explorer_by_sex()


@pytest.fixture(autouse=True)
def _clean_caches():
    """Each test starts from empty backend caches (fresh temp files)."""
    explorer_data._explorer_by_sex.cache_clear()
    explorer_data._pooled.cache_clear()
    explorer_data._analytics.cache_clear()
    explorer_data._extended.cache_clear()
    yield


def test_explorer_cache_invalidates_on_config_change(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.parquet"
    _frame().to_parquet(dataset)
    config_file = tmp_path / "pipeline.yaml"
    config_file.write_text(PIPELINE_TEMPLATE)
    variables_file = tmp_path / "variables.yaml"
    variables_file.write_text(VARIABLES)

    with patch.object(explorer_data, "processed_dataset", lambda: dataset), patch.object(
        config_mod, "config_path", lambda: config_file), patch.object(
        explorer_data, "config_path", lambda: config_file
    ), patch.object(config_mod, "variables_path", lambda: variables_file):
        # All cycles analytic: both 2005-2006 and 2021-2023 appear.
        first = _run()
        assert _analytic_cycles(first) == {"2005-2006", "2021-2023"}

        # Move the 2021-2023 cycle to dataset-only and force the config to be
        # re-read. The dataset mtime is untouched.
        moved = PIPELINE_TEMPLATE.replace(
            "dataset_only_cycles: []", 'dataset_only_cycles: ["2021-2023"]'
        )
        config_file.write_text(moved)
        # Writes within the same timestamp tick are invisible to mtime-based
        # invalidation; force a distinct one like a real edit would produce.
        os.utime(config_file, ns=(config_file.stat().st_mtime_ns + 10_000_000_000,) * 2)

        second = _run()
        # The second call must reflect the config edit: the dataset-only cycle
        # disappears from the analytic view entirely.
        assert _analytic_cycles(second) == {"2005-2006"}


def test_explorer_config_change_updates_estimates(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.parquet"
    _frame().to_parquet(dataset)
    config_file = tmp_path / "pipeline.yaml"
    config_file.write_text(PIPELINE_TEMPLATE)
    variables_file = tmp_path / "variables.yaml"
    variables_file.write_text(VARIABLES)

    with patch.object(explorer_data, "processed_dataset", lambda: dataset), patch.object(
        config_mod, "config_path", lambda: config_file), patch.object(
        explorer_data, "config_path", lambda: config_file
    ), patch.object(config_mod, "variables_path", lambda: variables_file):
        first = _run()
        weight = {r["value"]: r["weighted_n"] for r in first
                  if r["grouping"] == "cycle" and r["sex"] == "All"}
        elevated = {r["value"]: r["n"] * r["estimate"] / 100 for r in first
                    if r["grouping"] == "cycle" and r["sex"] == "All"}
        before = sum(elevated.values()) / sum(weight.values())

        moved = PIPELINE_TEMPLATE.replace(
            "dataset_only_cycles: []", 'dataset_only_cycles: ["2021-2023"]'
        )
        config_file.write_text(moved)
        # Writes within the same timestamp tick are invisible to mtime-based
        # invalidation; force a distinct one like a real edit would produce.
        os.utime(config_file, ns=(config_file.stat().st_mtime_ns + 10_000_000_000,) * 2)
        second = _run()

        after_records = [r for r in second
                         if r["grouping"] == "cycle" and r["sex"] == "All"]
        after = sum(
            r["n"] * r["estimate"] / 100 for r in after_records
        ) / sum(r["weighted_n"] for r in after_records)

        # With all rows analytic, the extended frame covers all six rows
        # (phq_elevated fraction = 3/6 = 0.5). After dropping the 2021-2023
        # rows (none elevated), only four 2005-2006 rows remain
        # (phq_elevated fraction = 3/4 = 0.75).
        assert before == pytest.approx(0.5)
        assert after == pytest.approx(0.75)
