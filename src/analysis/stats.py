"""Survey-weighted logistic regression for population-level associations.

Models are fit as weighted logistic regressions using the pooled sample weights
(pseudo-likelihood). When the survey design columns are present, standard errors
are clustered on the primary sampling unit (combined with the stratum, as PSU
codes repeat across strata) — the standard first-order complex-design correction.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.analysis.eda import OUTCOME, WEIGHT
from src.analysis.survey import cluster_ids, has_design_columns

COMPLETE_PREDICTORS = [
    "age_years",
    "sex",
    "race_ethnicity",
    "education",
    "poverty_income_ratio",
    "sleep_hours",
    "told_trouble_sleeping",
    "pa_any_active",
    "sedentary_minutes",
    "smoking_status",
    "drinking_frequency",
    "bmi",
    "diabetes_status",
    "condition_count",
    "health_insurance",
]


def _coerce_target(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[OUTCOME] = out[OUTCOME].astype(int)
    # Normalise weights to sum to the analytic sample size. Treating the pooled
    # survey weights as raw frequency weights would inflate the effective sample
    # size to ~sum(weights) (~200M) and make every confidence interval implausibly
    # tight. Point estimates are unchanged (scale-invariant); SEs stay realistic.
    w = out[WEIGHT].astype(float)
    out[WEIGHT] = w * (len(out) / w.sum())
    return out


def weighted_logit(df: pd.DataFrame, formula: str, design_based: bool = True):
    """Fit a weighted logistic regression from a statsmodels formula string.

    Uses GLM with a Binomial family so the pooled survey weights are applied as
    frequency weights (the discrete `Logit` estimator silently drops them).

    With ``design_based`` (the default), standard errors are clustered on the
    primary sampling unit. NHANES respondents within a PSU are more alike than
    two respondents drawn at random, so each contributes less independent
    information than a model-based standard error assumes; clustering on the
    PSU is the standard first-order correction and is what ``svyglm`` does.
    PSU codes repeat across strata, so they are combined with the stratum
    before use — see ``src.analysis.survey.cluster_ids``.

    Falls back to model-based errors when the design columns are absent, so a
    synthetic frame without them still fits.
    """
    data = _coerce_target(df)
    model = smf.glm(
        formula,
        data=data,
        family=sm.families.Binomial(),
        freq_weights=data[WEIGHT],
    )
    if design_based and has_design_columns(data):
        groups = cluster_ids(data)
        # The formula may drop rows with missing predictors; align the cluster
        # labels to the rows the model actually kept.
        kept = model.data.row_labels
        groups = pd.Series(groups, index=data.index).loc[kept].to_numpy()
        with warnings.catch_warnings():
            # statsmodels warns that cov_type is "not fully supported with
            # freq_weights". Checked against a hand-computed survey sandwich
            # (bread * meat * bread with weighted score contributions summed
            # within cluster): the standard errors agree to four significant
            # figures, so the weights do reach the covariance calculation and
            # the warning does not apply to this use. See
            # tests/test_survey.py::test_cluster_matches_manual_sandwich.
            warnings.filterwarnings("ignore", message="cov_type not fully supported")
            return model.fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
    return model.fit(disp=0)


def or_table(result, columns: list[str] | None = None) -> pd.DataFrame:
    """Odds ratios and 95% CIs from a fitted logistic model."""
    params = result.params
    ci = result.conf_int()
    table = pd.DataFrame(
        {"or": np.exp(params), "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]),
         "pvalue": result.pvalues}
    )
    if columns is not None:
        table = table.loc[[c for c in columns if c in table.index]]
    return table


def univariate_tables(df: pd.DataFrame, predictors: list[str]) -> dict[str, pd.DataFrame]:
    """Fit one weighted logit per predictor; return OR tables keyed by predictor."""
    data = _coerce_target(df)
    tables = {}
    for pred in predictors:
        if pred not in data.columns:
            continue
        formula = f"{OUTCOME} ~ C({pred})" if data[pred].dtype == object else f"{OUTCOME} ~ {pred}"
        try:
            result = weighted_logit(data, formula)
            tables[pred] = or_table(result)
        except Exception as exc:  # noqa: BLE001 - report and continue
            tables[pred] = pd.DataFrame({"error": [str(exc)]})
    return tables


def adjusted_model(df: pd.DataFrame, include_sex: bool = True) -> tuple[smf.logit, pd.DataFrame]:
    """Multivariable model with all major predictors, plus the OR table.

    ``include_sex=False`` drops the sex term (used for sex-stratified fits where
    sex is constant within a subset).

    Health insurance is adjusted for as a marker of access to care, distinct
    from income even though the two are correlated.

    Labour-force status is deliberately *excluded* despite showing the steepest
    univariate gradient in the dataset (11.1% not working vs 3.5% working, in
    men). Depression causes job loss at least as readily as job loss causes
    depression, so conditioning on employment would absorb variance that
    belongs to the exposures of interest and invite a causal reading the design
    cannot support. It is reported descriptively instead — see
    ``reports/eda/prevalence_table.csv``.
    """
    sex_term = "+ C(sex)" if include_sex else ""
    formula = (
        f"{OUTCOME} ~ "
        f"age_years + np.power(age_years, 2){sex_term} + C(race_ethnicity) + "
        "C(education) + poverty_income_ratio + C(health_insurance) + "
        "sleep_hours + np.power(sleep_hours, 2) + C(told_trouble_sleeping) + "
        "pa_any_active + sedentary_minutes + "
        "C(smoking_status) + drinking_frequency + "
        "bmi + C(diabetes_status) + condition_count"
    )
    data = _coerce_target(df)
    result = weighted_logit(data, formula)
    return result, or_table(result)


def run_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Targeted interaction tests (sleep x sex, PA x sex, sleep x PA)."""
    data = _coerce_target(df)
    tests = [
        ("sleep_x_sex", f"{OUTCOME} ~ age_years + C(sex)*sleep_hours"),
        ("pa_x_sex", f"{OUTCOME} ~ age_years + C(sex)*pa_any_active"),
        ("sleep_x_pa", f"{OUTCOME} ~ age_years + sleep_hours*pa_any_active"),
    ]
    rows = []
    for name, formula in tests:
        result = weighted_logit(data, formula)
        terms = [t for t in result.params.index if ":" in t]
        for term in terms:
            rows.append(
                {
                    "test": name,
                    "term": term,
                    "or": float(np.exp(result.params[term])),
                    "pvalue": float(result.pvalues[term]),
                }
            )
    return pd.DataFrame(rows)
