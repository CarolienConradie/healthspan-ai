"""Design-based variance estimation for the NHANES complex sample.

NHANES is a stratified, multistage probability sample. Treating it as a simple
random sample of weighted observations — which is what a naive weighted standard
error does — ignores both the clustering (respondents within a PSU resemble each
other, so each contributes less independent information than assumed) and the
stratification (which removes between-stratum variation and works the other
way). Ignoring both usually produces intervals that are too narrow.

This module implements Taylor-series linearization, the standard design-based
estimator, for a weighted proportion under a stratified multistage design. The
project previously reported weighted approximations and said so in its
limitations; these are the design-correct figures.

The estimator
-------------
For a ratio estimator ``p = sum(w*y) / sum(w)``, the linearized residual for
each observation is ``z = w * (y - p)``. Summing ``z`` within each PSU and
taking the between-PSU variance within each stratum gives

    V(p) = (1 / W^2) * sum_h [ n_h / (n_h - 1) * sum_i (z_hi - z_h_bar)^2 ]

where ``h`` indexes strata, ``i`` indexes PSUs within a stratum, ``n_h`` is the
number of PSUs in stratum ``h`` and ``W`` is the total weight. Strata with a
single PSU contribute no variance and are reported rather than silently
dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

WEIGHT = "sample_weight"
PSU = "survey_psu"
STRATA = "survey_strata"


@dataclass(frozen=True)
class DesignEstimate:
    """A design-based proportion with its linearized standard error."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    weighted_n: float
    design_effect: float
    singleton_strata: int

    def as_dict(self) -> dict:
        return {
            "estimate": self.estimate,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n": self.n,
            "weighted_n": self.weighted_n,
            "design_effect": self.design_effect,
            "singleton_strata": self.singleton_strata,
        }


def has_design_columns(df: pd.DataFrame) -> bool:
    return PSU in df.columns and STRATA in df.columns


def taylor_proportion(
    df: pd.DataFrame, value_col: str, level: float = 0.95, scale: float = 100.0
) -> DesignEstimate:
    """Weighted proportion with Taylor-linearized design-based variance.

    ``scale`` of 100 returns a percentage, matching the rest of the project's
    reporting. The design effect is the ratio of the design-based variance to
    the variance a simple random sample of the same size would give, so values
    above 1 quantify how much precision the clustering costs.
    """
    data = df[
        df[value_col].notna() & df[WEIGHT].notna() & df[WEIGHT].gt(0)
    ]
    if not has_design_columns(data) or data.empty:
        raise ValueError("Design columns are required for a design-based estimate")

    w = data[WEIGHT].to_numpy(dtype=float)
    y = data[value_col].to_numpy(dtype=float)
    total_weight = w.sum()
    p = float((w * y).sum() / total_weight)

    # Linearized residuals, aggregated to the PSU level within each stratum.
    residual = w * (y - p)
    frame = pd.DataFrame(
        {
            "stratum": data[STRATA].to_numpy(),
            "psu": data[PSU].to_numpy(),
            "z": residual,
        }
    )
    psu_totals = frame.groupby(["stratum", "psu"], observed=True)["z"].sum()

    variance = 0.0
    singletons = 0
    for _, group in psu_totals.groupby(level="stratum", observed=True):
        n_psu = len(group)
        if n_psu < 2:
            # A single PSU in a stratum carries no degrees of freedom for
            # between-PSU variance. Counted and reported, never silently used.
            singletons += 1
            continue
        deviations = group.to_numpy() - group.mean()
        variance += (n_psu / (n_psu - 1)) * float((deviations**2).sum())

    variance /= total_weight**2
    se = float(np.sqrt(max(variance, 0.0)))

    # Degrees of freedom for a stratified design: PSUs minus strata.
    n_psu_total = len(psu_totals)
    n_strata = psu_totals.index.get_level_values("stratum").nunique()
    dof = max(n_psu_total - n_strata, 1)
    critical = float(stats.t.ppf(0.5 + level / 2.0, dof))

    srs_variance = p * (1 - p) / len(data)
    deff = float(variance / srs_variance) if srs_variance > 0 else float("nan")

    return DesignEstimate(
        estimate=scale * p,
        se=scale * se,
        ci_low=scale * max(p - critical * se, 0.0),
        ci_high=scale * min(p + critical * se, 1.0),
        n=int(len(data)),
        weighted_n=float(total_weight),
        design_effect=deff,
        singleton_strata=singletons,
    )


def taylor_proportion_by(
    df: pd.DataFrame, value_col: str, group_col: str, level: float = 0.95
) -> pd.DataFrame:
    """Design-based proportions for each level of ``group_col``.

    Subgroup estimates use the full design (all strata and PSUs are retained,
    with non-members contributing zero to the numerator), which is the correct
    domain-estimation approach — subsetting the data first would drop PSUs and
    understate the variance.
    """
    data = df[df[group_col].notna()]
    rows = {}
    for label, group in data.groupby(group_col, observed=True):
        if group[value_col].notna().sum() == 0:
            continue
        rows[str(label)] = taylor_proportion(group, value_col, level=level).as_dict()
    table = pd.DataFrame(rows).T
    table.index.name = group_col
    return table


def cluster_ids(df: pd.DataFrame) -> np.ndarray:
    """Unique PSU identifiers for cluster-robust regression variance.

    PSU codes repeat across strata (they are 1, 2, 3 everywhere), so they must
    be combined with the stratum before being used as cluster labels — passing
    the raw PSU column would pool unrelated respondents into three giant
    clusters and badly distort the standard errors.
    """
    return (
        df[STRATA].astype(str) + "_" + df[PSU].astype(str)
    ).to_numpy()
