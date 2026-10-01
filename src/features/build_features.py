"""Feature engineering for the ML phase.

Derives model features from the processed analytical dataset without any target
leakage: the PHQ-9 outcome, weights and survey-design columns are never used as
features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "phq_elevated"

# Columns never used as features (identifiers, design, outcome, sleep sensitivity).
_EXCLUDED = {
    "SEQN",
    "cycle",
    "sample_weight",
    "survey_psu",
    "survey_strata",
    "phq_score",
    TARGET,
    "phq_valid_items",
    "sleep_hours_weekend",
    "pa_vigorous_work_days",
    "pa_vigorous_work_minutes",
    "pa_moderate_work_days",
    "pa_moderate_work_minutes",
    "pa_walk_bicycle_days",
    "pa_walk_bicycle_minutes",
    "pa_vigorous_recreation_days",
    "pa_vigorous_recreation_minutes",
    "pa_moderate_recreation_days",
    "pa_moderate_recreation_minutes",
}

CONTINUOUS_COLS = [
    "age_years",
    "sleep_hours",
    "sedentary_minutes",
    "drinking_frequency",
    "drinks_per_day_when_drinking",
    "bmi",
    "waist_circumference",
    "systolic_bp",
    "diastolic_bp",
    "poverty_income_ratio",
    "pa_total_met_min",
    "condition_count",
]

CATEGORICAL_COLS = [
    "sex",
    "race_ethnicity",
    "education",
    "marital_status",
    "snoring_frequency",
    "snort_stop_breathing_frequency",
    "told_trouble_sleeping",
    "daytime_sleepiness",
    "smoking_status",
    "diabetes_status",
]

BINARY_COLS = [
    "pa_any_active",
    "condition_asthma",
    "condition_arthritis",
    "condition_congestive_heart_failure",
    "condition_coronary_heart_disease",
    "condition_angina",
    "condition_heart_attack",
    "condition_stroke",
    "condition_emphysema",
    "condition_chronic_bronchitis",
    "condition_liver",
    "condition_thyroid",
    "condition_gout",
    "condition_cancer",
]

_PA_DOMAINS = [
    "pa_vigorous_work",
    "pa_moderate_work",
    "pa_walk_bicycle",
    "pa_vigorous_recreation",
    "pa_moderate_recreation",
]

_PA_MET = {
    "pa_vigorous_work": 8.0,
    "pa_moderate_work": 4.0,
    "pa_walk_bicycle": 4.0,
    "pa_vigorous_recreation": 8.0,
    "pa_moderate_recreation": 4.0,
}

CONDITION_FLAGS = [c for c in BINARY_COLS if c.startswith("condition_")]


def _derive_condition_count(df: pd.DataFrame) -> pd.Series:
    """Count of self-reported chronic conditions (NaN treated as absent)."""
    flags = df[CONDITION_FLAGS].astype(float)
    return flags.fillna(0.0).sum(axis=1)


def _derive_pa_met_minutes(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """MET-minutes/week per NHANES GPAQ appendix and an any-active flag.

    MET scores: vigorous = 8, moderate = 4, walking/bicycling = 4. A domain only
    contributes when the respondent reported being active in it; if a domain is
    missing the respondent is treated as not active in that domain (met-min = 0),
    but if *no* PA block was completed the total stays missing.
    """
    active_any = pd.Series(False, index=df.index)
    any_block = pd.Series(False, index=df.index)
    for domain in _PA_DOMAINS:
        indicator = df.get(domain)
        if indicator is None:
            continue
        any_block = any_block | indicator.notna()
        active = indicator.eq(1)
        active_any = active_any | active
    if not any_block.any():
        return pd.Series(np.nan, index=df.index, dtype=float), pd.Series(
            np.nan, index=df.index, dtype=float
        )
    total = pd.Series(0.0, index=df.index)
    for domain in _PA_DOMAINS:
        if domain not in df.columns:
            continue
        active = df[domain].eq(1)
        days = df[f"{domain}_days"].fillna(0.0)
        mins = df[f"{domain}_minutes"].fillna(0.0)
        total = total + np.where(active, days * mins * _PA_MET[domain], 0.0)
    total = total.where(any_block)
    active_any = active_any.where(any_block)
    return total, active_any.astype(float)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature-only DataFrame (no target or design columns)."""
    out = df.copy()
    pa_total, pa_active = _derive_pa_met_minutes(out)
    out["pa_total_met_min"] = pa_total
    out["pa_any_active"] = pa_active
    out["condition_count"] = _derive_condition_count(out)
    keep = [
        c
        for c in CONTINUOUS_COLS + CATEGORICAL_COLS + BINARY_COLS
        if c in out.columns
    ]
    return out[keep].copy()


def make_preprocessor(columns: list[str] | None = None):
    """Shared ColumnTransformer used by every model (consistent encodings).

    ``columns`` restricts it to a subset of the feature matrix, which the
    transport experiment needs: only 25 of the 36 features exist in the
    2021-2023 cycle, and a transformer that still names the other 11 cannot be
    fitted on that frame. Passing None keeps every column, so every existing
    caller is unaffected and the encodings they produce are unchanged.
    """
    def present(names: list[str]) -> list[str]:
        return names if columns is None else [c for c in names if c in columns]

    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    binary = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
        ]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, present(CONTINUOUS_COLS)),
            ("bin", binary, present(BINARY_COLS)),
            ("cat", categorical, present(CATEGORICAL_COLS)),
        ]
    )
    return pre
