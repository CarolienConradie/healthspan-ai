"""Tests for cross-cycle merging and pooled weights."""

from __future__ import annotations

import pandas as pd
import pytest
import yaml

from src.data.merge import merge_cycles
from src.utils.config import load_config

PIPELINE = {
    "cycles": [
        {"label": "2007-2008", "year": 2007, "suffix": "E"},
        {"label": "2017-2018", "year": 2017, "suffix": "J"},
    ],
    "components": {"demo": "DEMO", "dpq": "DPQ"},
    "base_url": "https://example.test",
    "pooled_weight_basis": "duration-scaled WTMEC2YR",
    "survey_design": {"psu": "SDMVPSU", "strata": "SDMVSTRA", "weight": "WTMEC2YR"},
}

VARIABLES = {
    "variables": [
        {
            "clean": "age_years",
            "domain": "demographics",
            "type": "continuous",
            "source": "RIDAGEYR",
            "description": "age",
            "component": "demo",
        },
        {
            "clean": "sleep_hours_weekend",
            "domain": "sleep",
            "type": "continuous",
            "source": "SLD013",
            "description": "weekend sleep",
            "cycles": ["2017-2018"],
            "component": "slq",
        },
    ],
    "phq_items": ["DPQ010"],
}


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump(PIPELINE))
    (tmp_path / "variables.yaml").write_text(yaml.safe_dump(VARIABLES))
    return load_config(tmp_path / "pipeline.yaml", tmp_path / "variables.yaml")


def test_merge_concat_and_pooled_weights(cfg):
    early = pd.DataFrame(
        {
            "SEQN": [1, 2],
            "cycle": "2007-2008",
            "age_years": [30.0, 40.0],
            "sample_weight": [1200.0, 2400.0],
        }
    )
    late = pd.DataFrame(
        {
            "SEQN": [3, 4],
            "cycle": "2017-2018",
            "age_years": [50.0, 60.0],
            "sample_weight": [3600.0, 6000.0],
            "sleep_hours_weekend": [7.0, 8.0],
        }
    )
    pooled = merge_cycles(cfg, [early, late])
    assert len(pooled) == 4
    assert pooled["sleep_hours_weekend"].isna().sum() == 2  # filled NaN for 2007-2008
    assert pooled["sleep_hours_weekend"].notna().sum() == 2
    # pooled weights = raw weight x cycle duration / total years (2.0/4.0 = 0.5)
    assert pooled.loc[pooled.SEQN == 1, "sample_weight"].iloc[0] == pytest.approx(600.0)
    assert pooled.loc[pooled.SEQN == 4, "sample_weight"].iloc[0] == pytest.approx(3000.0)


def test_merge_rejects_missing_core_column(cfg):
    early = pd.DataFrame({"SEQN": [1], "cycle": "2007-2008", "sample_weight": [1.0]})
    late = pd.DataFrame(
        {"SEQN": [3], "cycle": "2017-2018", "age_years": [50.0], "sample_weight": [1.0]}
    )
    with pytest.raises(ValueError, match="age_years"):
        merge_cycles(cfg, [early, late])


def test_merge_drops_duplicate_seqn(cfg):
    early = pd.DataFrame(
        {"SEQN": [1, 1], "cycle": "2007-2008", "age_years": [30.0, 30.0], "sample_weight": [1.0, 1.0]}
    )
    late = pd.DataFrame({"SEQN": [2], "cycle": "2017-2018", "age_years": [40.0], "sample_weight": [1.0]})
    pooled = merge_cycles(cfg, [early, late])
    assert len(pooled) == 2
    assert pooled["SEQN"].is_unique
