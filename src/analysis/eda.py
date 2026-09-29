"""Survey-weighted exploratory data analysis helpers.

All population estimates use the pooled sample weight — each cycle's MEC weight
scaled by its share of the pooled time span (see ``src.data.merge``) — so that
they represent the non-institutionalised US population, not the raw sample.
The standard errors here are the naive weighted approximations: they treat the
weighted observations as an independent sample and do not adjust for the
stratified multistage design. The design-based estimator (Taylor linearization,
clustered on PSU within stratum) lives in ``src.analysis.survey``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOME = "phq_elevated"
WEIGHT = "sample_weight"

_Z = 1.96  # 95% CI multiplier


# Grouping variables for the weighted prevalence tables. Defined here rather
# than in run_eda so that consumers which only need the column list (the API
# explorer) do not import the plotting stack.
GROUP_VARIABLES = [
    "cycle",
    "sex",
    "age_group",
    "race_ethnicity",
    "education",
    "marital_status",
    "pir_bin",
    "sleep_bin",
    "snoring_frequency",
    "snort_stop_breathing_frequency",
    "told_trouble_sleeping",
    "daytime_sleepiness",
    "smoking_status",
    "drinking_frequency",
    "diabetes_status",
    "bmi_bin",
    "condition_count",
    "health_insurance",
    "labor_force_status",
]

CONTINUOUS_BY_OUTCOME = [
    "age_years",
    "poverty_income_ratio",
    "sleep_hours",
    "sedentary_minutes",
    "bmi",
    "waist_circumference",
    "systolic_bp",
    "diastolic_bp",
    "drinks_per_day_when_drinking",
]


# Smallest unweighted denominator a published subgroup estimate may rest on.
# NCHS guidance is to withhold estimates from cells too small to support them;
# treatment_gap already drew the line here, and the Explorer now uses the same
# number so one rule governs every subgroup surface.
MIN_RELIABLE_N = 80


def _valid(df: pd.DataFrame, value_col: str, group_col: str | None) -> pd.DataFrame:
    data = df[df[value_col].notna() & df[WEIGHT].notna() & df[WEIGHT].gt(0)]
    if group_col is not None:
        data = data[data[group_col].notna()]
    return data


def weighted_proportion(
    df: pd.DataFrame, value_col: str, group_col: str | None = None
) -> pd.DataFrame:
    """Weighted proportion (0-100) of a binary outcome, optionally by group."""
    data = _valid(df, value_col, group_col)

    def _calc(g: pd.DataFrame) -> pd.Series:
        w = g[WEIGHT].to_numpy()
        y = g[value_col].to_numpy()
        den = w.sum()
        p = float((y * w).sum() / den)
        se = float(np.sqrt((w**2 * (y - p) ** 2).sum()) / den)
        return pd.Series(
            {
                "n": int(len(g)),
                "weighted_n": den,
                "estimate": 100.0 * p,
                "se": 100.0 * se,
                # The Wald limits are unbounded, and the small cells this
                # groups into (the high end of condition_count has single-digit
                # denominators) ran them past both ends of the scale — the
                # Explorer served six records with a negative prevalence. The
                # design-based estimator clamps for the same reason; see
                # survey.taylor_proportion. Clamping bounds the limit without
                # touching the point estimate or the reported se, so a wide
                # interval still reads as wide.
                "ci_low": 100.0 * max(p - _Z * se, 0.0),
                "ci_high": 100.0 * min(p + _Z * se, 1.0),
            }
        )

    if group_col is None:
        return _calc(data).to_frame().T
    return data.groupby(group_col, sort=True, dropna=False).apply(_calc)


def weighted_mean(
    df: pd.DataFrame, value_col: str, group_col: str | None = None
) -> pd.DataFrame:
    """Weighted mean of a continuous value, optionally by group."""
    data = _valid(df, value_col, group_col)

    def _calc(g: pd.DataFrame) -> pd.Series:
        w = g[WEIGHT].to_numpy()
        y = g[value_col].to_numpy()
        den = w.sum()
        m = float((y * w).sum() / den)
        se = float(np.sqrt((w**2 * (y - m) ** 2).sum()) / den)
        return pd.Series(
            {
                "n": int(len(g)),
                "weighted_n": den,
                "estimate": m,
                "se": se,
                "ci_low": m - _Z * se,
                "ci_high": m + _Z * se,
            }
        )

    if group_col is None:
        return _calc(data).to_frame().T
    return data.groupby(group_col, sort=True, dropna=False).apply(_calc)


def missingness_by_cycle(df: pd.DataFrame) -> pd.DataFrame:
    """Fraction missing per variable, per cycle (for availability gating checks)."""
    analytic = [c for c in df.columns if c not in {"SEQN", "survey_psu", "survey_strata"}]
    return df.groupby("cycle")[analytic].apply(lambda g: g.isna().mean()).round(4)


def complete_case_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to respondents with a valid PHQ-9 target (the analytic sample)."""
    return df[df[OUTCOME].notna()].copy()


# --- categorical binning helpers (defined here so stats/EDA share them) ------

AGE_BINS = [19, 29, 39, 49, 59, 69, 80]
AGE_LABELS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-80"]

SLEEP_BINS = [0, 6, 7, 8, 9, 30]
SLEEP_LABELS = ["<6h", "6-7h", "7-8h", "8-9h", ">=9h"]

BMI_BINS = [0, 18.5, 25, 30, 35, 100]
BMI_LABELS = ["Underweight", "Normal", "Overweight", "Obese I", "Obese II+"]

PIR_BINS = [0, 1.0, 2.0, 3.0, 4.0, 5.01]
PIR_LABELS = ["<1.0", "1.0-1.99", "2.0-2.99", "3.0-3.99", ">=4.0"]


def add_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Attach derived categorical columns (age group, sleep, BMI, income, PA)."""
    out = df.copy()
    out["age_group"] = pd.cut(out["age_years"], bins=AGE_BINS, labels=AGE_LABELS)
    out["sleep_bin"] = pd.cut(out["sleep_hours"], bins=SLEEP_BINS, labels=SLEEP_LABELS)
    out["bmi_bin"] = pd.cut(out["bmi"], bins=BMI_BINS, labels=BMI_LABELS)
    out["pir_bin"] = pd.cut(
        out["poverty_income_ratio"], bins=PIR_BINS, labels=PIR_LABELS
    )
    for d in ["vigorous_work", "moderate_work", "walk_bicycle",
              "vigorous_recreation", "moderate_recreation"]:
        if f"pa_{d}" not in out.columns:
            continue
        active = out[f"pa_{d}"] == 1
        days = out[f"pa_{d}_days"]
        mins = out[f"pa_{d}_minutes"]
        out[f"pa_{d}_met_min"] = np.where(active, days * mins, 0.0)
        out[f"pa_{d}_met_min"] = out[f"pa_{d}_met_min"].where(
            active | out[f"pa_{d}"].notna()
        )
    pa_domain_cols = [
        f"pa_{d}"
        for d in ["vigorous_work", "moderate_work", "walk_bicycle",
                  "vigorous_recreation", "moderate_recreation"]
        if f"pa_{d}" in out.columns
    ]
    if pa_domain_cols:
        domains = out[pa_domain_cols]
        active = domains.eq(1).any(axis=1)
        responded = domains.notna().any(axis=1)
        out["pa_any_active"] = active.where(responded).astype(float)
    return out
