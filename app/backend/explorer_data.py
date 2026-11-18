"""Sex-stratified explorer data and sex-specific dataset stats.

Women and men are analysed as separate populations, so the explorer and the
home page surface prevalence and key associations broken down by sex. Data is
computed from the processed parquet and cached; the cache key embeds the file
modification times so a rebuild of the dataset or adjusted models is picked up
on the next request without a process restart.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.eda import (
    GROUP_VARIABLES,
    MIN_RELIABLE_N,
    OUTCOME,
    add_bins,
    complete_case_outcome,
    weighted_proportion,
)
from src.data.files import processed_dataset
from src.utils.config import config_path, get_config
from src.utils.paths import REPO_ROOT, reports_dir

SEXES = ("Female", "Male")

# Adjusted-model terms to surface on the home page, per sex.
_KEY_TERMS = [
    ("C(told_trouble_sleeping)[T.Yes]", "Trouble sleeping (OR)"),
    ("pa_any_active", "Physical activity (OR)"),
    ("sleep_hours", "Sleep hours (OR / h)"),
    ("condition_count", "Per extra condition (OR)"),
    ("poverty_income_ratio", "Income-to-poverty ratio (OR)"),
]


def _prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Add derived bins/counts; null non-comparable columns on dataset-only rows.

    The 2021-2023 cycle is a dataset-only surface. Its physical-activity and
    sleep items were redesigned, and its conditions questionnaire omits several
    MCQ160 items, so pa_any_active, condition_count and the PHQ-9 outcome are
    set to NaN for those rows. They stay browseable in the dataset but never
    enter a prevalence or association estimate, keeping the explorer consistent
    with the analytic home page.
    """
    binned = add_bins(complete_case_outcome(raw))
    condition_cols = [c for c in binned.columns if c.startswith("condition_")]
    binned["condition_count"] = binned[condition_cols].sum(axis=1)
    cfg = get_config()
    non_analytic = ~binned["cycle"].isin(cfg.analytic_cycle_labels())
    if non_analytic.any():
        binned.loc[non_analytic, ["condition_count", "pa_any_active", OUTCOME]] = np.nan
    return binned


def _cache_key() -> tuple[int, ...]:
    """Mtimes of every input that changes the cached results.

    Includes the pipeline config, not just the data files. Which cycles count as
    analytic is a config decision, so a config edit changes every derived number
    while leaving the parquet untouched; keying only on the data would serve
    stale results until the process restarted.
    """
    paths = [
        processed_dataset(),
        config_path(),
        *(reports_dir() / "eda" / f"adjusted_model_{sex.lower()}.csv" for sex in SEXES),
    ]
    return tuple(int(p.stat().st_mtime_ns) if p.exists() else 0 for p in paths)


@lru_cache(maxsize=1)
def _pooled(version: int) -> pd.DataFrame:
    return pd.read_parquet(processed_dataset())


@lru_cache(maxsize=1)
def _analytics(version: tuple) -> pd.DataFrame:
    raw = _pooled(version[0])
    raw = raw[raw["cycle"].isin(get_config().analytic_cycle_labels())]
    return _prepare(raw)


@lru_cache(maxsize=1)
def _extended(version: tuple) -> pd.DataFrame:
    return _prepare(_pooled(version[0]))


@lru_cache(maxsize=1)
def _explorer_by_sex(version: tuple) -> list[dict]:
    df = _extended(version)
    records = []
    for grouping in GROUP_VARIABLES:
        subsets = [(None, df)]
        subsets += [(sex, df[df["sex"] == sex]) for sex in SEXES]
        for sex, sub in subsets:
            tab = weighted_proportion(sub, OUTCOME, grouping).reset_index()
            value_col = tab.columns[0]
            tab = tab.rename(columns={value_col: "value"})
            tab["grouping"] = grouping
            tab["sex"] = sex or "All"
            records.append(tab)
    table = pd.concat(records, ignore_index=True)
    table = table[table["value"].notna()]
    return [_suppress_if_too_small(row) for row in table.to_dict("records")]


def _suppress_if_too_small(row: dict) -> dict:
    """Withhold an estimate the denominator cannot support, keeping the count.

    The high end of condition_count reaches single-digit cells, and one held a
    single respondent — served as "0.0%, CI 0.0-0.0", which renders as the most
    precise row in the table rather than the least. Blanking the estimate while
    keeping n is what tells the reader the cell exists and why it is empty;
    dropping the row silently would just make the group disappear.

    The weighted total goes with the estimate. For a one-respondent cell it is
    that respondent's survey weight, which is a person-level value; for any
    small cell it lets the estimate be backed out of neighbouring rows. The
    unweighted n is what explains the suppression, so that is what stays.
    """
    if row["n"] >= MIN_RELIABLE_N:
        row["suppressed"] = False
        return row
    return {
        **row,
        "weighted_n": None,
        "estimate": None,
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "suppressed": True,
    }


def explorer_by_sex() -> list[dict]:
    version = _cache_key()
    return _explorer_by_sex(version)


@lru_cache(maxsize=1)
def _adjusted_by_sex(version: tuple) -> dict[str, dict]:
    outdir = reports_dir() / "eda"
    result: dict[str, dict] = {}
    for sex in SEXES:
        path = outdir / f"adjusted_model_{sex.lower()}.csv"
        if not path.exists():
            continue
        tab = pd.read_csv(path).set_index("term")
        result[sex] = {
            label: {
                "or": round(float(tab.loc[term, "or"]), 2),
                "ci_low": round(float(tab.loc[term, "ci_low"]), 2),
                "ci_high": round(float(tab.loc[term, "ci_high"]), 2),
            }
            for term, label in _KEY_TERMS
            if term in tab.index
        }
    return result


def _display_path(path: Path) -> str:
    """A source path as the reader should see it: relative to the repository.

    These were absolute, so every response carried the serving machine's home
    directory and username — harmless to the numbers, but not something a
    public page (or the static export of it) should publish.
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:  # relocated outside the repo, e.g. via ARTIFACTS_DIR
        return resolved.name


@lru_cache(maxsize=1)
def _dataset_by_sex(version: tuple) -> dict:
    df = _analytics(version)
    overall = weighted_proportion(df, OUTCOME).iloc[0]
    by_sex = weighted_proportion(df, OUTCOME, "sex")
    prevalence = {
        sex: {
            "prevalence_pct": round(float(by_sex.loc[sex, "estimate"]), 2),
            "ci_low": round(float(by_sex.loc[sex, "ci_low"]), 2),
            "ci_high": round(float(by_sex.loc[sex, "ci_high"]), 2),
            "n": int(by_sex.loc[sex, "n"]),
            "n_positive": int(df.loc[df["sex"] == sex, OUTCOME].sum()),
        }
        for sex in SEXES
    }
    return {
        "overall_prevalence_pct": round(float(overall["estimate"]), 2),
        "sex": prevalence,
        "associations": _adjusted_by_sex(version),
        "sources": [_display_path(Path(__file__)), _display_path(processed_dataset())],
    }


def dataset_by_sex() -> dict:
    return _dataset_by_sex(_cache_key())
