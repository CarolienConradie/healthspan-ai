"""Data validation: check raw NHANES files contain the expected columns."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger

log = get_logger(__name__)


# SAS transport files store the integer code 0 as the tiny float 2**-260
# (~5.4e-79). Without correction, any variable with a 0 category (e.g. DPQ010
# "not at all", WTMEC2YR) would silently become NaN / fail exact-zero matches.
_TINY_ZERO = 1e-9


def _fix_xpt_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise XPT tiny-float zeros back to exact 0.0 in float columns."""
    for col in df.columns:
        if df[col].dtype.kind == "f":
            mask = df[col].abs() < _TINY_ZERO
            if mask.any():
                df.loc[mask, col] = 0.0
    return df


def read_xpt(path: Path) -> pd.DataFrame:
    """Read a NHANES transport (.xpt) file into a DataFrame.

    NHANES character data is ISO-8859-1 (Latin-1), but most files are pure
    ASCII and decode as UTF-8. Some files (e.g. the RXQ_RX prescription
    files) contain Latin-1 bytes that are invalid UTF-8, so try UTF-8 first
    and fall back to Latin-1.
    """
    try:
        df = pd.read_sas(path, format="xport", encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_sas(path, format="xport", encoding="latin-1")
    return _fix_xpt_zeros(df)


def find_column(df: pd.DataFrame, name: str) -> str | None:
    """Resolve a column name case-insensitively (handles MCQ160A vs MCQ160a)."""
    if name in df.columns:
        return name
    upper = df.columns.str.upper()
    if name.upper() in set(upper):
        return df.columns[list(upper).index(name.upper())]
    return None


def validate_columns(df: pd.DataFrame, required: list[str], file_label: str) -> list[str]:
    """Check required columns exist. Returns list of missing column names."""
    missing = []
    for col in required:
        if find_column(df, col) is None:
            missing.append(col)
    if missing:
        log.warning("%s missing columns: %s", file_label, missing)
    return missing


def validate_raw_file(path: Path, required: list[str], file_label: str) -> pd.DataFrame:
    """Load a raw file and fail loudly if required columns are absent."""
    df = read_xpt(path)
    missing = validate_columns(df, required, file_label)
    if missing:
        raise ValueError(
            f"{file_label} ({path}) is missing required columns: {missing}. "
            f"Available: {sorted(df.columns)}"
        )
    log.info("%s: %s rows, %s columns (all required present)", file_label, len(df), len(df.columns))
    return df
