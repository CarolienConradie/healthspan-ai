"""Tests for configuration loading and cycle/source resolution."""

from __future__ import annotations

import pytest
import yaml

from src.utils.config import load_config

PIPELINE = {
    "cycles": [
        {"label": "2007-2008", "year": 2007, "suffix": "E"},
        {"label": "2017-2018", "year": 2017, "suffix": "J"},
    ],
    "components": {"demo": "DEMO", "dpq": "DPQ", "slq": "SLQ", "alq": "ALQ"},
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
            "clean": "sleep_hours",
            "domain": "sleep",
            "type": "continuous",
            "source": "SLD010H",
            "description": "sleep",
            "by_cycle": {"2015-2016": "SLD012", "2017-2018": "SLD012"},
            "component": "slq",
        },
        {
            "clean": "snoring_frequency",
            "domain": "sleep",
            "type": "categorical",
            "source": "SLQ030",
            "description": "snore",
            "cycles": ["2007-2008", "2017-2018"],
            "component": "slq",
        },
        {
            "clean": "drinking_frequency",
            "domain": "lifestyle",
            "type": "categorical",
            "derive": "drinking_frequency",
            "description": "drink",
        },
    ],
    "phq_items": ["DPQ010", "DPQ020"],
}


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump(PIPELINE))
    (tmp_path / "variables.yaml").write_text(yaml.safe_dump(VARIABLES))
    return load_config(tmp_path / "pipeline.yaml", tmp_path / "variables.yaml")


def test_load_config_populates_specs(cfg):
    assert cfg.pooled_weight_basis == "duration-scaled WTMEC2YR"
    assert cfg.variables["age_years"].source == "RIDAGEYR"
    assert cfg.variables["drinking_frequency"].derive == "drinking_frequency"


def test_source_for_by_cycle_override(cfg):
    assert cfg.source_for("sleep_hours", "2007-2008") == "SLD010H"
    assert cfg.source_for("sleep_hours", "2017-2018") == "SLD012"
    assert cfg.source_for("sleep_hours", "2015-2016") == "SLD012"


def test_cycles_field_parses(cfg):
    assert cfg.variables["snoring_frequency"].cycles == ("2007-2008", "2017-2018")
    assert cfg.variables["age_years"].cycles is None


def test_cycle_labels(cfg):
    assert cfg.cycle_labels() == ["2007-2008", "2017-2018"]


def test_file_name_suffix_and_prefix():
    from src.utils.config import Cycle

    assert Cycle("2011-2012", 2011, "G").file_name("DEMO") == "DEMO_G"
    pre = Cycle("2017-2020", 2017, "K", duration=3.2, file_prefix="P_")
    assert pre.file_name("DEMO") == "P_DEMO"
