"""Rao-Wu rescaled bootstrap replicate weights for the NHANES design.

Why this exists
---------------
The project's documented limitation was that "replicate-weight variance is not
implemented": variance came from Taylor linearization only, and every
prediction the API served carried no uncertainty at all. Both gaps have the
same root — nothing in the codebase could resample the *design* rather than the
rows.

Resampling rows independently (the ordinary bootstrap in
``src/models/uncertainty.py``) treats 37,191 respondents as 37,191 independent
draws. They are not: NHANES selects PSUs within strata, and people in the same
PSU resemble each other, which is why the design effect here is about 2.6. An
interval built by resampling rows is therefore roughly 1.6x too narrow.

The method
----------
Rao and Wu (1988), in the rescaled form given by Rust and Rao (1996). For each
stratum *h* with *n_h* PSUs, draw *m_h* PSUs with replacement and rescale:

    w_i* = w_i * [1 - sqrt(m_h/(n_h-1)) + sqrt(m_h/(n_h-1)) * (n_h/m_h) * r_hi]

where ``r_hi`` counts how often respondent *i*'s PSU was drawn.

This module takes **m_h = n_h - 1**, which matters for two reasons. It makes
the bracket collapse to ``(n_h/m_h) * r_hi``, so replicate weights are never
negative — and with the other common choice, m_h = n_h, a 2-PSU stratum
produces a weight of 1 - sqrt(2) < 0 for any PSU not drawn, which no weighted
estimator in this project accepts. It is also the standard choice for a design
like this one: 109 of NHANES' 114 strata here have exactly 2 PSUs, where
m_h = 1 makes each replicate a half-sample, the same construction balanced
repeated replication uses.

The variance of a statistic across B replicates is then

    V = (1/B) * sum_b (theta_b - theta_full)^2

with no finite-population correction, which is what NCHS assumes for the
public-release files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# 200 replicates puts the Monte Carlo error on a standard error at roughly
# 5%, which is well inside the precision anything here is reported to, and
# keeps a full refit pass to a couple of minutes.
N_REPLICATES = 200
RANDOM_STATE = 42


@dataclass(frozen=True)
class ReplicateWeights:
    """``weights`` is (n_replicates, n_rows), aligned to ``index``."""

    weights: np.ndarray
    index: pd.Index
    n_strata: int
    n_clusters: int

    @property
    def n_replicates(self) -> int:
        return int(self.weights.shape[0])

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.weights.T,
            index=self.index,
            columns=[f"rep_{i:03d}" for i in range(self.n_replicates)],
        )


def make_replicate_weights(
    weight: pd.Series,
    design: pd.DataFrame,
    n_replicates: int = N_REPLICATES,
    random_state: int = RANDOM_STATE,
) -> ReplicateWeights:
    """Rao-Wu rescaled bootstrap weights for one analytic sample.

    ``design`` must carry ``survey_strata`` and ``survey_psu`` for every row of
    ``weight``. A stratum with a single PSU cannot contribute variance and is
    passed through unchanged rather than dropped, which is the conventional
    (slightly conservative) treatment and avoids silently deleting respondents.
    """
    if not weight.index.equals(design.index):
        raise ValueError("weight and design must share an index")

    strata = design["survey_strata"].to_numpy()
    psu = design["survey_psu"].to_numpy()
    base = weight.to_numpy(dtype=float)
    rng = np.random.default_rng(random_state)

    replicates = np.tile(base, (n_replicates, 1))
    n_clusters = 0

    for stratum in np.unique(strata):
        in_stratum = strata == stratum
        psus = np.unique(psu[in_stratum])
        n_h = psus.size
        n_clusters += n_h

        # One PSU carries no within-stratum information; leaving its weights at
        # the base value contributes zero variance from this stratum.
        if n_h < 2:
            continue

        m_h = n_h - 1
        scale = np.sqrt(m_h / (n_h - 1))  # == 1.0 by construction of m_h
        factor = scale * (n_h / m_h)

        # Which rows belong to which PSU, once per stratum rather than per
        # replicate: this loop runs 114 times over ~37k rows and the masks
        # dominate the cost otherwise.
        masks = [in_stratum & (psu == p) for p in psus]

        draws = rng.integers(0, n_h, size=(n_replicates, m_h))
        for b in range(n_replicates):
            counts = np.bincount(draws[b], minlength=n_h)
            for j, mask in enumerate(masks):
                replicates[b, mask] = base[mask] * (1.0 - scale + factor * counts[j])

    return ReplicateWeights(
        weights=replicates,
        index=weight.index,
        n_strata=int(np.unique(strata).size),
        n_clusters=n_clusters,
    )


def replicate_variance(
    full_estimate: float, replicate_estimates: np.ndarray
) -> dict[str, float]:
    """Design-based variance, standard error and 95% interval.

    The variance is taken about the *full-sample* estimate rather than the mean
    of the replicates, which is what the Rao-Wu estimator specifies; using the
    replicate mean instead quietly removes any bias the resampling introduces
    and reports a smaller variance than the design implies.
    """
    estimates = np.asarray(replicate_estimates, dtype=float)
    estimates = estimates[np.isfinite(estimates)]
    if estimates.size < 2:
        nan = float("nan")
        return {"estimate": float(full_estimate), "se": nan, "lo": nan, "hi": nan,
                "n_replicates": int(estimates.size)}

    variance = float(np.mean((estimates - full_estimate) ** 2))
    se = float(np.sqrt(variance))
    return {
        "estimate": float(full_estimate),
        "se": se,
        "lo": float(full_estimate - 1.96 * se),
        "hi": float(full_estimate + 1.96 * se),
        "n_replicates": int(estimates.size),
    }


def design_effect(
    values: np.ndarray, weight: np.ndarray, design_se: float
) -> float:
    """Ratio of the design-based variance to simple random sampling's.

    Uses the same reference as ``src/analysis/survey.taylor_proportion``:
    ``p(1 - p) / n`` with the **unweighted** n. That convention bundles two
    distinct costs — unequal weighting and clustering — into one number, which
    is what "design effect 2.6" in this project's documentation means. Keeping
    the definition identical is what lets the Taylor and replicate estimates be
    quoted side by side; computing it against Kish's effective sample size
    instead isolates clustering and returns about 1.25 on the same data, a
    number that would look like a contradiction rather than a decomposition.
    Use ``design_effect_components`` when the split is what you want.

    Defined for a **proportion**: ``values`` must be 0/1. The SRS reference
    p(1-p)/n is meaningless otherwise, and silently returns a huge number for a
    mean-zero continuous variable rather than failing.
    """
    values = np.asarray(values, dtype=float)
    weight = np.asarray(weight, dtype=float)
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError(
            "design_effect is defined for a proportion; values must be 0/1."
        )
    mean = float((weight * values).sum() / weight.sum())
    srs_var = mean * (1.0 - mean) / values.size
    return float(design_se**2 / srs_var) if srs_var > 0 else float("nan")


def design_effect_components(
    values: np.ndarray, weight: np.ndarray, design_se: float
) -> dict[str, float]:
    """Split the design effect into its weighting and clustering parts.

    ``weighting`` is Kish's ratio, the price of unequal selection probabilities
    alone. ``clustering`` compares the realised design variance against an SRS
    reference that already pays that price, so it is what the PSU structure adds
    on top. Their product is ``total``, the conventionally reported figure.
    """
    values = np.asarray(values, dtype=float)
    weight = np.asarray(weight, dtype=float)
    n_eff = float(weight.sum() ** 2 / (weight**2).sum())
    mean = float((weight * values).sum() / weight.sum())

    srs_var = mean * (1.0 - mean) / values.size
    srs_var_effective = mean * (1.0 - mean) / n_eff
    total = float(design_se**2 / srs_var) if srs_var > 0 else float("nan")
    clustering = (
        float(design_se**2 / srs_var_effective) if srs_var_effective > 0 else float("nan")
    )
    return {
        "total": total,
        "weighting": float(values.size / n_eff),
        "clustering": clustering,
        "effective_n": n_eff,
    }


def replicate_prevalence(
    data: pd.DataFrame,
    outcome: str,
    weight_col: str = "sample_weight",
    n_replicates: int = N_REPLICATES,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Design-based prevalence of ``outcome`` via replicate weights.

    The counterpart to ``src/analysis/survey.taylor_proportion``: same quantity,
    independent variance approximation. Reported together so each is a check on
    the other rather than an article of faith.
    """
    frame = data[data[outcome].notna()].copy()
    weight = frame[weight_col].astype(float)
    weight = weight.where(weight.gt(0))
    frame = frame[weight.notna()]
    weight = weight.dropna()

    values = frame[outcome].astype(float).to_numpy()
    reps = make_replicate_weights(
        weight,
        frame[["survey_strata", "survey_psu"]],
        n_replicates=n_replicates,
        random_state=random_state,
    )

    base = weight.to_numpy()
    full = float((base * values).sum() / base.sum())
    estimates = np.array(
        [float((rw * values).sum() / rw.sum()) for rw in reps.weights]
    )

    out = replicate_variance(full, estimates)
    out["design_effect"] = design_effect(values, base, out["se"])
    out["components"] = {
        key: round(value, 3)
        for key, value in design_effect_components(values, base, out["se"]).items()
    }
    out["n_strata"] = reps.n_strata
    out["n_clusters"] = reps.n_clusters
    return out
