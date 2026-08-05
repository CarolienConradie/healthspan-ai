"""Data cleaning and harmonisation.

Transforms raw NHANES files for one cycle into a standardised, analyst-facing
DataFrame. Handles: codebook recoding, NHANES missing sentinels, PHQ-9 total
score generation, and cross-cycle harmonisation (sleep duration, BP readings,
alcohol frequency).

Coded survey responses are converted into understandable values using the
value_map in configs/variables.yaml. Refused/don't-know sentinels become NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.files import raw_file
from src.data.validate import find_column, validate_raw_file
from src.utils.config import Cycle, ProjectConfig, VariableSpec
from src.utils.logging import get_logger

log = get_logger(__name__)

PHQ_MAX_TOTAL = 27
PHQ_ELEVATED_THRESHOLD = 10  # Kroenke et al. 2001: >=10 indicates moderate-severity symptoms
ADULT_MIN_AGE = 20  # analytic cohort: adults only (DPQ/PHQ administered to 20+)

# Defensive copy of the XPT tiny-zero bound (raw values are normalised in
# read_xpt; this guards against float-code mismatches in value maps).
_TINY_ZERO = 1e-9

# ALQ120U units -> days per year multiplier (NHANES ALQ codebook).
_ALQ_UNIT_TO_DAYS = {1: 365.25, 2: 52.14, 3: 12, 4: 1.0}

# Days/year -> ALQ121-style ordinal frequency (0=never, 1=every day, 10=1-2x/year).
_ALQ_DAYS_BINS = [-1, 0.5, 2.5, 6.5, 11.5, 20.5, 45.5, 75.5, 180.5, 260.5, 300.5, np.inf]
_ALQ_DAYS_LABELS = [0, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]

# ALQ121 category -> midpoint days per year (2017-2020 harmonisation).
_ALQ121_DAYS_MIDPOINT = {0: 0.0, 1: 365.0, 2: 260.0, 3: 182.0, 4: 104.0, 5: 52.0,
                         6: 30.0, 7: 12.0, 8: 9.0, 9: 4.5, 10: 1.5}


def _as_numeric_map(value_map: dict) -> dict:
    """Coerce value-map keys to match pandas numeric dtypes."""
    return {float(k): v for k, v in value_map.items()}


def _recode(series: pd.Series, spec: VariableSpec) -> pd.Series:
    values = series.copy()
    if pd.api.types.is_numeric_dtype(values):
        values = pd.to_numeric(values, errors="coerce")
        values = values.where(values.abs() >= _TINY_ZERO, 0.0)
    else:
        values = values.astype("string")

    if spec.value_map:
        if pd.api.types.is_numeric_dtype(values):
            mapping = _as_numeric_map(spec.value_map)
        else:
            mapping = {str(k): v for k, v in spec.value_map.items()}
        out = values.map(mapping)
        return out.where(values.notna())

    if spec.missing_codes:
        values = values.replace(spec.missing_codes, np.nan)
    if spec.special_codes:
        values = values.replace(spec.special_codes)
    return values


def _mean_readings(component_df: pd.DataFrame, source: str) -> pd.Series:
    """Mean across numbered readings (BPXSY1..3 / BPXDI1..3)."""
    stem = source[:-1]
    cols = []
    for n in range(1, 4):
        col = find_column(component_df, f"{stem}{n}")
        if col is not None:
            cols.append(col)
    if not cols:
        return pd.Series(np.nan, index=component_df.index)
    block = component_df[cols].apply(pd.to_numeric, errors="coerce")
    return block.mean(axis=1, skipna=True)


def _derive_drinking_frequency(component_df: pd.DataFrame, cycle: Cycle) -> pd.Series:
    """Harmonised ordinal drinking frequency (0=never ... 1=every day).

    2017-2020 uses ALQ121 directly (categorical 0-10). Earlier cycles derive
    days/year from ALQ120Q x ALQ120U and bin to the same ordinal scale.
    """
    alq121 = find_column(component_df, "ALQ121")
    if alq121 is not None:
        s = pd.to_numeric(component_df[alq121], errors="coerce")
        return s.replace([77, 99], np.nan)

    q = find_column(component_df, "ALQ120Q")
    u = find_column(component_df, "ALQ120U")
    if q is None or u is None:
        log.warning("Cycle %s: neither ALQ121 nor ALQ120Q/ALQ120U found", cycle.label)
        return pd.Series(np.nan, index=component_df.index)
    qs = pd.to_numeric(component_df[q], errors="coerce").replace([777, 999], np.nan)
    us = pd.to_numeric(component_df[u], errors="coerce").replace([7, 9], np.nan)
    unit = us.map(_ALQ_UNIT_TO_DAYS)
    days = (qs * unit).where(qs.notna() & unit.notna())
    days = days.where(qs != 0, 0.0)  # Q=0 -> never drank in past 12 months (unit not asked)
    return pd.cut(days, bins=_ALQ_DAYS_BINS, labels=_ALQ_DAYS_LABELS, right=True).astype(float)


def _derive_smoking_status(smq_df: pd.DataFrame) -> pd.Series:
    """Current smoking status among adults.

    SMQ040 (current frequency) is only asked of ever-smokers (SMQ020=1); people
    who never smoked 100+ cigarettes are mapped to "Not at all" so they form the
    reference group instead of being missing.
    """
    status = pd.Series(index=smq_df.index, dtype="object")
    cur = find_column(smq_df, "SMQ040")
    if cur is not None:
        cur = pd.to_numeric(smq_df[cur], errors="coerce").replace([7, 9], np.nan)
        status.loc[cur == 1] = "Every day"
        status.loc[cur == 2] = "Some days"
        status.loc[cur == 3] = "Not at all"
    ever = find_column(smq_df, "SMQ020")
    if ever is not None:
        ever = pd.to_numeric(smq_df[ever], errors="coerce").replace([7, 9], np.nan)
        status.loc[ever == 2] = "Not at all"
    return status


def _derive_grip(mgx_df: pd.DataFrame) -> pd.Series:
    """Combined grip strength (kg): mean of each hand's best of three trials.

    MGX files record MGXH1T1..3 (hand 1) and MGXH2T1..3 (hand 2); per-hand
    maximum is taken over the three trials, then averaged across hands.
    """
    def best(hand: str) -> pd.Series:
        cols = [find_column(mgx_df, f"MGXH{hand}T{n}") for n in (1, 2, 3)]
        cols = [c for c in cols if c is not None]
        if not cols:
            return pd.Series(np.nan, index=mgx_df.index)
        return mgx_df[cols].apply(pd.to_numeric, errors="coerce").max(axis=1)

    h1 = best("1")
    h2 = best("2")
    combined = pd.concat([h1, h2], axis=1).mean(axis=1, skipna=True)
    return combined.where(combined.notna() | h1.notna() | h2.notna())


def _derive(cfg: ProjectConfig, cycle: Cycle, component_df: dict[str, pd.DataFrame], name: str) -> pd.Series:
    if name == "drinking_frequency":
        return _derive_drinking_frequency(component_df["alq"], cycle)
    if name == "smoking_status":
        return _derive_smoking_status(component_df["smq"])
    if name == "grip":
        return _derive_grip(component_df["mgx"])
    raise ValueError(f"Unknown derived variable: {name}")


def _add_phq(cfg: ProjectConfig, dpq_df: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """Compute PHQ-9 total score and the elevated-symptoms binary target.

    The DPQ file only contains rows for respondents who completed the screener,
    so PHQ columns are joined on SEQN rather than assigned positionally.
    """
    found = []
    for item in cfg.phq_items:
        col = find_column(dpq_df, item)
        if col is None:
            log.warning("PHQ item %s not found in DPQ file", item)
            continue
        found.append(col)
    if len(found) < 9:
        log.warning("Only %s/9 PHQ items present; PHQ target will be all-missing", len(found))
        out["phq_score"] = np.nan
        out["phq_elevated"] = np.nan
        out["phq_valid_items"] = 0
        return out

    items = dpq_df[found].apply(pd.to_numeric, errors="coerce")
    items = items.where(items.isin([0, 1, 2, 3]))
    complete = items.notna().all(axis=1)
    score = items.sum(axis=1, min_count=9).where(complete)
    phq = pd.DataFrame({"SEQN": dpq_df["SEQN"].astype("int64")})
    phq["phq_score"] = score
    phq["phq_elevated"] = np.where(score >= PHQ_ELEVATED_THRESHOLD, 1, 0).astype("float64")
    phq["phq_elevated"] = phq["phq_elevated"].where(score.notna())
    phq["phq_valid_items"] = items.notna().sum(axis=1)
    out["SEQN"] = out["SEQN"].astype("int64")
    out = out.merge(phq, on="SEQN", how="left")
    return out


def _attach(out: pd.DataFrame, seqn: pd.Series, name: str, values: pd.Series) -> pd.DataFrame:
    """Merge a computed column onto `out` by SEQN.

    NHANES component files have different row counts and SEQN orderings than the
    demographic file (subsets / age-restricted samples), so values must be joined
    on SEQN rather than assigned positionally.
    """
    tmp = pd.DataFrame({"SEQN": seqn.astype("int64"), name: values.to_numpy()})
    return out.merge(tmp, on="SEQN", how="left")


_DERIVE_COMPONENT = {"drinking_frequency": "alq", "smoking_status": "smq", "grip": "mgx"}


def clean_cycle(cfg: ProjectConfig, cycle: Cycle) -> pd.DataFrame:
    """Produce a standardised cleaned DataFrame for a single cycle."""
    component_df: dict[str, pd.DataFrame] = {}
    for component, stem in cfg.components.items():
        if not cfg.component_available(component, cycle.label):
            log.info("Skipping %s for %s (not released)", stem, cycle.label)
            continue
        path = raw_file(cycle, stem)
        component_df[component] = validate_raw_file(path, ["SEQN"], cycle.file_name(stem))

    demo = component_df["demo"]
    out = pd.DataFrame({"SEQN": demo["SEQN"].astype("int64")})

    for spec in cfg.variables.values():
        if spec.clean == "phq_score":
            continue
        if spec.derive:
            comp_name = _DERIVE_COMPONENT[spec.derive]
            if spec.cycles and cycle.label not in spec.cycles:
                continue
            if not cfg.component_available(comp_name, cycle.label):
                continue
            values = _derive(cfg, cycle, component_df, spec.derive)
            out = _attach(out, component_df[comp_name]["SEQN"], spec.clean, values)
            continue
        if spec.component is None:
            log.warning("Skipping %s (no component)", spec.clean)
            continue
        if spec.cycles and cycle.label not in spec.cycles:
            continue
        comp_name = spec.by_cycle_component.get(cycle.label, spec.component)
        if not cfg.component_available(comp_name, cycle.label):
            continue
        source = cfg.source_for(spec.clean, cycle.label)
        if source is None:
            continue
        comp_df = component_df[comp_name]
        if spec.component == "demo":
            # `out` is built directly from the demo frame, so indices align.
            col = find_column(comp_df, source)
            out[spec.clean] = _recode(comp_df[col], spec)
            continue
        if spec.aggregate == "mean":
            values = _mean_readings(comp_df, source)
            out = _attach(out, comp_df["SEQN"], spec.clean, values)
            continue
        col = find_column(comp_df, source)
        if col is None:
            log.warning("Cycle %s: source %s not found for %s", cycle.label, source, spec.clean)
            out[spec.clean] = np.nan
            continue
        values = _recode(comp_df[col], spec)
        out = _attach(out, comp_df["SEQN"], spec.clean, values)

    out = _add_phq(cfg, component_df["dpq"], out)
    out["cycle"] = cycle.label
    out = out[out["age_years"] >= ADULT_MIN_AGE].reset_index(drop=True)
    log.info("Cycle %s cleaned: %s adults 20+", cycle.label, len(out))
    return out


def clean_all_cycles(cfg: ProjectConfig) -> list[pd.DataFrame]:
    frames = [clean_cycle(cfg, cycle) for cycle in cfg.cycles]
    for cycle, frame in zip(cfg.cycles, frames, strict=True):
        log.info("Cycle %s cleaned: %s rows, %s cols", cycle.label, len(frame), len(frame.columns))
    return frames
