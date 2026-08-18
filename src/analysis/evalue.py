"""E-values: how strong would unmeasured confounding have to be?

This project's headline association — a doctor-told sleep complaint and
elevated depressive symptoms — is adjusted for income, education, age,
ethnicity, chronic conditions, smoking, activity and sleep duration. It is
still observational, and the obvious objection is that something unmeasured
drives both. Saying "residual confounding is possible" in a limitations section
concedes the point without quantifying it.

The E-value (VanderWeele & Ding, *Ann Intern Med* 2017) makes it concrete: it
is the minimum strength of association, on the risk-ratio scale, that an
unmeasured confounder would need with *both* the exposure and the outcome —
above and beyond the measured covariates — to explain away the observed effect.
A large E-value means no plausible single confounder could account for the
result; a small one means the finding is fragile.

For a risk ratio RR >= 1:

    E = RR + sqrt(RR * (RR - 1))

and the E-value for the confidence limit closest to the null is computed the
same way, which is the more conservative and more useful number.

Odds ratios for a common outcome overstate the risk ratio, so an OR is first
converted with the square-root approximation RR ~ sqrt(OR), as VanderWeele and
Ding recommend for outcomes above roughly 15%. Elevated depressive symptoms run
at about 9% overall but exceed 15% in several subgroups, so the conversion is
applied throughout and stated rather than quietly skipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Outcome prevalence above which the odds ratio meaningfully overstates the
# risk ratio and the square-root conversion is warranted.
RARE_OUTCOME_THRESHOLD = 0.15


@dataclass(frozen=True)
class EValue:
    """E-values for a point estimate and for its confidence limit."""

    point: float
    limit: float
    observed: float
    converted_rr: float

    def as_dict(self) -> dict:
        return {
            "e_value_point": self.point,
            "e_value_limit": self.limit,
            "observed": self.observed,
            "risk_ratio": self.converted_rr,
        }


def _evalue_from_rr(rr: float) -> float:
    """E-value for a single risk ratio; symmetric about the null."""
    if not np.isfinite(rr) or rr <= 0:
        return float("nan")
    # A protective effect is mirrored: the E-value for RR is that of 1/RR.
    if rr < 1:
        rr = 1.0 / rr
    if np.isclose(rr, 1.0):
        return 1.0
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def odds_to_risk_ratio(odds_ratio: float, rare: bool = False) -> float:
    """Approximate a risk ratio from an odds ratio.

    For a rare outcome the two coincide. Otherwise the square-root
    approximation is used, which is the convention in the E-value literature.
    """
    if rare:
        return odds_ratio
    return float(np.sqrt(odds_ratio)) if odds_ratio >= 1 else float(1 / np.sqrt(1 / odds_ratio))


def evalue(
    odds_ratio: float,
    ci_low: float,
    ci_high: float,
    rare: bool = False,
) -> EValue:
    """E-value for an odds ratio and the confidence limit nearest the null."""
    rr = odds_to_risk_ratio(odds_ratio, rare)

    # The limit closest to the null is the one that matters: if a confounder
    # could move the effect to that limit, the finding is already in doubt.
    if odds_ratio >= 1:
        limit_or = max(ci_low, 1.0) if ci_low > 1 else 1.0
    else:
        limit_or = min(ci_high, 1.0) if ci_high < 1 else 1.0

    limit_rr = odds_to_risk_ratio(limit_or, rare) if limit_or != 1.0 else 1.0

    return EValue(
        point=_evalue_from_rr(rr),
        limit=_evalue_from_rr(limit_rr),
        observed=float(odds_ratio),
        converted_rr=float(rr),
    )


def evalue_table(
    table: pd.DataFrame,
    or_col: str = "or",
    low_col: str = "ci_low",
    high_col: str = "ci_high",
    term_col: str = "term",
    rare: bool = False,
) -> pd.DataFrame:
    """E-values for every row of an odds-ratio table."""
    rows = []
    for _, row in table.iterrows():
        result = evalue(row[or_col], row[low_col], row[high_col], rare=rare)
        rows.append({term_col: row[term_col], **result.as_dict()})
    return pd.DataFrame(rows)
