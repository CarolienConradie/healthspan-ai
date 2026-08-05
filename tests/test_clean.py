"""Tests for cleaning, recoding, PHQ scoring, and derived variables."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.data.clean import (
    _add_phq,
    _attach,
    _derive,
    _derive_drinking_frequency,
    _derive_grip,
    _derive_smoking_status,
    _mean_readings,
    _recode,
)
from src.utils.config import Cycle

DPQ_ITEMS = [f"DPQ{i:02d}0" for i in range(1, 10)]


def make_spec(**overrides):
    defaults = dict(
        clean="x",
        domain="test",
        type="categorical",
        source="SRC",
        description="",
        component="demo",
        value_map={},
        special_codes={},
        missing_codes=[],
        aggregate=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def nan_eq(a, b):
    return (pd.isna(a) and pd.isna(b)) or a == b


def assert_nanaware(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=False):
        assert nan_eq(a, b), (a, b)


def make_cycle(label="2017-2018"):
    return Cycle(label=label, year=int(label[:4]), suffix="J")


def test_recode_value_map():
    spec = make_spec(value_map={1: "Yes", 2: "No"}, missing_codes=[7, 9])
    s = pd.Series([1.0, 2.0, 7.0, 9.0, np.nan])
    out = _recode(s, spec)
    assert_nanaware(list(out), ["Yes", "No", np.nan, np.nan, np.nan])


def test_recode_missing_and_special_codes():
    spec = make_spec(missing_codes=[77, 99], special_codes={14: 14.0})
    s = pd.Series([7.0, 14.0, 77.0, 99.0, 8.0])
    out = _recode(s, spec)
    assert_nanaware(list(out), [7.0, 14.0, np.nan, np.nan, 8.0])


def test_recode_value_map_handles_tiny_zero_source():
    spec = make_spec(value_map={0: "Never", 1: "Once"})
    s = pd.Series([2 ** -260, 1.0])
    out = _recode(s, spec)
    assert list(out) == ["Never", "Once"]


def test_mean_readings_averages_present_readings():
    df = pd.DataFrame({"BPXSY1": [120.0], "BPXSY2": [130.0], "BPXSY3": [np.nan]})
    out = _mean_readings(df, "BPXSY1")
    assert np.isclose(out.iloc[0], 125.0)


def test_mean_readings_returns_nan_when_none_present():
    df = pd.DataFrame({"BPXSY1": [np.nan, np.nan]})
    out = _mean_readings(df, "BPXSY1")
    assert np.isnan(out.iloc[0])


def test_add_phq_scores_and_joins_on_seqn_not_position():
    """DPQ rows arrive in a different order to `out`; SEQN join must realign."""
    out = pd.DataFrame({"SEQN": [101, 102, 103, 104]})
    dpq = pd.DataFrame(
        {
            "SEQN": [104, 102, 103],
            # 102: all 1s -> 9 (not elevated); 103: all 2s -> 18 (elevated);
            # 104: missing one item -> invalid.
            **{item: [1.0, 1.0, 2.0] for item in DPQ_ITEMS},
        }
    )
    dpq.loc[0, "DPQ010"] = np.nan  # respondent 104 has an incomplete screener
    cfg = SimpleNamespace(phq_items=DPQ_ITEMS)
    result = _add_phq(cfg, dpq, out)
    scored = result.set_index("SEQN")
    assert scored.loc[102, "phq_score"] == 9.0
    assert scored.loc[102, "phq_elevated"] == 0
    assert scored.loc[103, "phq_score"] == 18.0
    assert scored.loc[103, "phq_elevated"] == 1
    assert np.isnan(scored.loc[104, "phq_score"])
    assert np.isnan(scored.loc[101, "phq_score"])
    assert np.isnan(scored.loc[101, "phq_valid_items"])


def test_add_phq_threshold_and_complete_case_only():
    out = pd.DataFrame({"SEQN": [1, 2]})
    dpq = pd.DataFrame(
        {"SEQN": [1, 2], **{item: [0.0, 3.0] for item in DPQ_ITEMS}}
    )
    cfg = SimpleNamespace(phq_items=DPQ_ITEMS)
    result = _add_phq(cfg, dpq, out).set_index("SEQN")
    assert result.loc[1, "phq_score"] == 0.0
    assert result.loc[1, "phq_elevated"] == 0
    assert result.loc[2, "phq_score"] == 27.0
    assert result.loc[2, "phq_elevated"] == 1


def test_derive_drinking_frequency_alq121_direct():
    df = pd.DataFrame({"ALQ121": [0.0, 5.0, 77.0, 99.0, np.nan]})
    out = _derive_drinking_frequency(df, make_cycle())
    assert_nanaware(list(out), [0.0, 5.0, np.nan, np.nan, np.nan])


def test_derive_drinking_frequency_alq120_bins():
    df = pd.DataFrame(
        {
            "ALQ120Q": [0.0, 1.0, 1.0, 365.0, 999.0],
            "ALQ120U": [np.nan, 1.0, 4.0, 1.0, 1.0],  # 1=times/day, 4=times/year
        }
    )
    out = _derive_drinking_frequency(df, make_cycle("2009-2010"))
    # Q=0 -> never (0); 1/day -> every day (1); 1/year -> 1-2x/year (10);
    # 365/day -> capped to every day (1); 999 -> missing.
    assert_nanaware(list(out), [0.0, 1.0, 10.0, 1.0, np.nan])


def test_derive_smoking_status_never_smokers_map_to_not_at_all():
    df = pd.DataFrame(
        {
            "SMQ020": [1.0, 1.0, 2.0, 7.0],
            "SMQ040": [1.0, 3.0, np.nan, 2.0],
        }
    )
    out = _derive_smoking_status(df)
    assert list(out) == ["Every day", "Not at all", "Not at all", "Some days"]


def test_derive_grip_uses_best_of_three_per_hand_mean():
    df = pd.DataFrame(
        {
            "MGXH1T1": [30.0, 40.0],
            "MGXH1T2": [32.0, 45.0],
            "MGXH1T3": [31.0, 38.0],
            "MGXH2T1": [28.0, 35.0],
            "MGXH2T2": [29.0, 37.0],
            "MGXH2T3": [np.nan, 33.0],
        }
    )
    out = _derive_grip(df)
    # hand1 best 32, hand2 best 29 -> (32+29)/2 = 30.5
    assert np.isclose(out.iloc[0], 30.5)
    # hand1 best 45, hand2 best 37 -> (45+37)/2 = 41.0
    assert np.isclose(out.iloc[1], 41.0)


def test_derive_grip_missing_when_no_trials():
    df = pd.DataFrame({"MGXH1T1": [np.nan], "MGXH2T1": [np.nan]})
    out = _derive_grip(df)
    assert np.isnan(out.iloc[0])


def test_derive_dispatch_unknown_raises():
    df = pd.DataFrame({"ALQ121": [1.0]})
    cfg = SimpleNamespace()
    component_df = {"alq": df, "smq": df}
    try:
        _derive(cfg, make_cycle(), component_df, "nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_attach_joins_by_seqn():
    out = pd.DataFrame({"SEQN": [1, 2, 3]})
    values = pd.Series([10.0, 20.0])  # indexed by the component file's position
    seqn = pd.Series([2, 3])
    result = _attach(out, seqn, "col", values).set_index("SEQN")
    assert result.loc[1, "col"] is np.nan or pd.isna(result.loc[1, "col"])
    assert result.loc[2, "col"] == 10.0
    assert result.loc[3, "col"] == 20.0
