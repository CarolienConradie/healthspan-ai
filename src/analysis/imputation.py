"""Multiple imputation for missing predictors, with Rubin's rules.

The project analyses complete cases, which discards a lot: systolic blood
pressure is missing for a quarter of respondents, sleep duration for one in
seven, BMI and waist for one in fourteen. Complete-case analysis is only
unbiased when data are missing completely at random, which is implausible here
— blood pressure is missing largely for people who did not attend or complete
the examination, and attendance is related to health, age and income.

Multiple imputation by chained equations (MICE) fits a model for each variable
with missing values conditional on the others, draws several completed
datasets, analyses each, and pools the results with Rubin's rules so the extra
uncertainty from imputing is carried into the standard errors rather than
ignored.

The outcome itself is *not* imputed. PHQ-9 is the thing being measured, and
imputing it would manufacture the quantity the study reports. Respondents
without a PHQ-9 score stay excluded, which is stated as a limitation.

Rubin's rules
-------------
For estimates ``Q_i`` with variances ``U_i`` across ``m`` imputations:

    Qbar = mean(Q_i)                    pooled estimate
    Ubar = mean(U_i)                    within-imputation variance
    B    = var(Q_i, ddof=1)             between-imputation variance
    T    = Ubar + (1 + 1/m) * B         total variance

with degrees of freedom from Barnard & Rubin (1999).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

DEFAULT_IMPUTATIONS = 5
DEFAULT_MAX_ITER = 10


@dataclass(frozen=True)
class PooledEstimate:
    """A parameter pooled across imputations by Rubin's rules."""

    term: str
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    fraction_missing_info: float
    n_imputations: int

    def as_dict(self) -> dict:
        return {
            "term": self.term,
            "estimate": self.estimate,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "fraction_missing_info": self.fraction_missing_info,
            "n_imputations": self.n_imputations,
        }


def missingness(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Share of missing values per column, highest first."""
    share = df[columns].isna().mean().mul(100).round(2)
    return (
        share.sort_values(ascending=False)
        .rename("percent_missing")
        .to_frame()
        .rename_axis("column")
    )


def impute(
    df: pd.DataFrame,
    columns: list[str],
    n_imputations: int = DEFAULT_IMPUTATIONS,
    max_iter: int = DEFAULT_MAX_ITER,
    random_state: int = 42,
) -> list[pd.DataFrame]:
    """Return ``n_imputations`` completed copies of ``df``.

    Only ``columns`` are imputed, and they are imputed from each other. Each
    imputation uses a different seed and ``sample_posterior`` so the draws
    differ — otherwise every "imputation" would be identical and the
    between-imputation variance would collapse to zero, silently understating
    uncertainty.
    """
    completed = []
    for i in range(n_imputations):
        imputer = IterativeImputer(
            max_iter=max_iter,
            random_state=random_state + i,
            sample_posterior=True,
        )
        values = imputer.fit_transform(df[columns])
        filled = df.copy()
        filled[columns] = values
        completed.append(filled)
    return completed


def pool(estimates: list[pd.Series], variances: list[pd.Series]) -> pd.DataFrame:
    """Combine per-imputation estimates with Rubin's rules."""
    q = pd.concat(estimates, axis=1)
    u = pd.concat(variances, axis=1)
    m = q.shape[1]

    qbar = q.mean(axis=1)
    ubar = u.mean(axis=1)
    b = q.var(axis=1, ddof=1) if m > 1 else pd.Series(0.0, index=q.index)
    total = ubar + (1 + 1 / m) * b
    se = np.sqrt(total)

    # Barnard-Rubin degrees of freedom; guards against B = 0, where the
    # expression is undefined and the answer is simply "no missing information".
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = ((1 + 1 / m) * b) / total
        lam = lam.fillna(0.0).clip(lower=0.0, upper=1 - 1e-12)
        dof = (m - 1) / np.where(lam > 0, lam**2, np.inf)
    dof = pd.Series(np.where(np.isfinite(dof), dof, 1e6), index=q.index)
    critical = pd.Series(stats.t.ppf(0.975, dof), index=q.index)

    return pd.DataFrame(
        {
            "estimate": qbar,
            "se": se,
            "ci_low": qbar - critical * se,
            "ci_high": qbar + critical * se,
            "fraction_missing_info": lam,
            "n_imputations": m,
        }
    )


def pooled_odds_ratios(
    frames: list[pd.DataFrame],
    fit: Callable[[pd.DataFrame], object],
) -> pd.DataFrame:
    """Fit a model on each imputed frame and pool the log-odds, then exponentiate.

    Pooling happens on the log-odds scale, where the estimates are
    approximately normal, and the interval is transformed afterwards. Pooling
    odds ratios directly would bias the result.
    """
    estimates, variances = [], []
    for frame in frames:
        result = fit(frame)
        estimates.append(result.params)
        variances.append(result.bse**2)

    pooled = pool(estimates, variances)
    return pd.DataFrame(
        {
            "term": pooled.index,
            "or": np.exp(pooled["estimate"]),
            "ci_low": np.exp(pooled["ci_low"]),
            "ci_high": np.exp(pooled["ci_high"]),
            "fraction_missing_info": pooled["fraction_missing_info"],
            "n_imputations": pooled["n_imputations"],
        }
    ).reset_index(drop=True)
