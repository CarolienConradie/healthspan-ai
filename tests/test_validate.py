"""Tests for raw-file reading and validation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.validate import _fix_xpt_zeros, find_column


def test_fix_xpt_zeros_converts_tiny_float_to_zero():
    df = pd.DataFrame({"code": [2 ** -260, 1.0, np.nan], "id": [1, 2, 3]})
    out = _fix_xpt_zeros(df)
    assert out["code"].iloc[0] == 0.0
    assert out["code"].iloc[1] == 1.0
    assert np.isnan(out["code"].iloc[2])


def test_fix_xpt_zeros_leaves_nonzero_untouched():
    df = pd.DataFrame({"v": [5.0, -3.0, 0.5]})
    out = _fix_xpt_zeros(df)
    assert list(out["v"]) == [5.0, -3.0, 0.5]


def test_fix_xpt_zeros_ignores_integer_columns():
    df = pd.DataFrame({"i": [0, 1, 2]})
    assert _fix_xpt_zeros(df)["i"].tolist() == [0, 1, 2]


def test_find_column_is_case_insensitive():
    df = pd.DataFrame({"Mcq160A": [1]})
    assert find_column(df, "MCQ160A") == "Mcq160A"
    assert find_column(df, "mcq160a") == "Mcq160A"
    assert find_column(df, "NOPE") is None
