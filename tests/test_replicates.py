"""Rao-Wu rescaled bootstrap weights.

A wrong rescaling constant does not crash and does not look wrong: it produces
intervals that are quietly too narrow or too wide, which is exactly the failure
this whole module exists to fix. So the tests here check the construction
against its algebra, and then check that it recovers a variance that is known
by independent means — a clustered population simulated with a design effect
the theory predicts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.replicates import (
    design_effect,
    design_effect_components,
    make_replicate_weights,
    replicate_variance,
)


def _design(n_strata: int, psu_per_stratum: int, per_psu: int) -> tuple:
    """A balanced design: strata x PSUs x respondents, unit weights."""
    rows = []
    for h in range(n_strata):
        for p in range(psu_per_stratum):
            rows.extend([(h, p)] * per_psu)
    design = pd.DataFrame(rows, columns=["survey_strata", "survey_psu"])
    weight = pd.Series(np.ones(len(design)), index=design.index)
    return weight, design


def test_replicate_weights_are_never_negative():
    """The reason m_h = n_h - 1 is used at all.

    With m_h = n_h a 2-PSU stratum yields 1 - sqrt(2) < 0 for an undrawn PSU,
    and every weighted estimator in this project rejects a negative weight.
    """
    weight, design = _design(n_strata=40, psu_per_stratum=2, per_psu=25)
    reps = make_replicate_weights(weight, design, n_replicates=50, random_state=1)

    assert reps.weights.min() >= 0.0


def test_two_psu_stratum_becomes_a_half_sample():
    """With n_h = 2, m_h = 1: one PSU doubles, the other goes to zero."""
    weight, design = _design(n_strata=1, psu_per_stratum=2, per_psu=10)
    reps = make_replicate_weights(weight, design, n_replicates=20, random_state=2)

    for row in reps.weights:
        doubled = np.isclose(row, 2.0).sum()
        zeroed = np.isclose(row, 0.0).sum()
        assert doubled == 10 and zeroed == 10, row


def test_three_psu_stratum_uses_the_right_rescaling():
    """n_h = 3, m_h = 2: weights must be 1.5 * (times drawn), so 0, 1.5 or 3."""
    weight, design = _design(n_strata=1, psu_per_stratum=3, per_psu=5)
    reps = make_replicate_weights(weight, design, n_replicates=40, random_state=3)

    allowed = {0.0, 1.5, 3.0}
    assert set(np.round(np.unique(reps.weights), 6)).issubset(allowed)
    # Each replicate draws m_h = 2 PSUs, so the stratum total is preserved.
    assert np.allclose(reps.weights.sum(axis=1), len(design))


def test_replicate_totals_are_unbiased_for_the_base_total():
    """Averaged over replicates, the weights must return the original total.

    Two different claims, with very different convergence rates. Every
    *individual* replicate preserves the total exactly, because m_h PSUs are
    drawn and rescaled by n_h/m_h — that is checked to floating-point. A single
    row's mean weight only converges at the Monte Carlo rate: in a 2-PSU
    stratum a row's weight is 0 or 2 with equal probability, so over B
    replicates its mean has a standard error of 2*sqrt(0.25/B) ~ 0.05 at
    B = 400. The per-row tolerance is set from that, not from wishful thinking.
    """
    n_reps = 400
    weight, design = _design(n_strata=30, psu_per_stratum=2, per_psu=20)
    reps = make_replicate_weights(weight, design, n_replicates=n_reps, random_state=4)

    # Exact, per replicate.
    assert reps.weights.sum(axis=1) == pytest.approx(
        np.full(n_reps, float(weight.sum()))
    )

    # Monte Carlo, per row: allow 4 standard errors.
    standard_error = 2 * np.sqrt(0.25 / n_reps)
    assert reps.weights.mean(axis=0) == pytest.approx(
        weight.to_numpy(), abs=4 * standard_error
    )

    # The grand mean converges much faster and should be tight.
    assert reps.weights.mean() == pytest.approx(1.0, abs=0.01)


def test_a_single_psu_stratum_contributes_no_variance_and_is_not_dropped():
    """A lone PSU cannot be resampled; its respondents must still be there."""
    weight, design = _design(n_strata=1, psu_per_stratum=1, per_psu=12)
    reps = make_replicate_weights(weight, design, n_replicates=10, random_state=5)

    assert reps.weights.shape == (10, 12)
    assert np.allclose(reps.weights, 1.0)


def test_mismatched_index_is_refused():
    weight, design = _design(n_strata=2, psu_per_stratum=2, per_psu=5)
    with pytest.raises(ValueError, match="share an index"):
        make_replicate_weights(weight.reset_index(drop=True).iloc[:-1], design)


def test_replicate_variance_is_taken_about_the_full_sample_estimate():
    """Not about the replicate mean, which would understate the variance."""
    replicates = np.array([1.0, 2.0, 3.0, 4.0])
    out = replicate_variance(full_estimate=0.0, replicate_estimates=replicates)

    # mean((x - 0)^2) = 7.5, not the variance about the replicate mean (1.25).
    assert out["se"] == pytest.approx(np.sqrt(7.5))
    assert out["lo"] == pytest.approx(-1.96 * np.sqrt(7.5))


def test_replicate_variance_survives_a_failed_replicate():
    out = replicate_variance(0.5, np.array([0.4, np.nan, 0.6, np.inf]))
    assert out["n_replicates"] == 2
    assert np.isfinite(out["se"])


def test_replicate_variance_needs_at_least_two_usable_replicates():
    out = replicate_variance(0.5, np.array([np.nan, np.nan]))
    assert np.isnan(out["se"])


def _clustered_binary(
    n_strata: int, per_psu: int, cluster_sd: float, seed: int
) -> tuple:
    """A clustered 0/1 outcome, plus the ICC actually realised in the draw.

    Each PSU gets a shared offset on the log-odds scale, so respondents in a PSU
    are correlated. The design effect for a mean with equal cluster sizes m is
    1 + (m - 1) * ICC, and the ICC is measured from the generated data with the
    one-way ANOVA estimator rather than assumed from the latent-scale parameter
    — the two are not equal for a binary outcome, and asserting against the
    latent value would be testing the wrong number.
    """
    rng = np.random.default_rng(seed)
    weight, design = _design(n_strata, psu_per_stratum=2, per_psu=per_psu)

    values = np.empty(len(design))
    groups = design.groupby(["survey_strata", "survey_psu"]).groups
    for rows in groups.values():
        idx = np.asarray(rows)
        logit = np.log(0.1 / 0.9) + rng.normal(0.0, cluster_sd)
        values[idx] = rng.binomial(1, 1 / (1 + np.exp(-logit)), size=idx.size)

    # One-way ANOVA estimate of the intracluster correlation.
    cluster_means = np.array([values[np.asarray(r)].mean() for r in groups.values()])
    m = per_psu
    grand = values.mean()
    between = m * ((cluster_means - grand) ** 2).sum() / (len(cluster_means) - 1)
    within = sum(
        ((values[np.asarray(r)] - values[np.asarray(r)].mean()) ** 2).sum()
        for r in groups.values()
    ) / (len(values) - len(cluster_means))
    icc = (between - within) / (between + (m - 1) * within)
    return values, weight, design, float(icc)


def test_replicate_variance_recovers_a_known_design_effect():
    """The headline claim: this is design-based variance, not row resampling.

    A clustered binary population is simulated, its ICC measured, and the
    replicate standard error checked against the design effect theory predicts
    for it, 1 + (m - 1) * ICC. An ordinary row bootstrap would sit near 1 here
    and fail outright. The tolerance is wide because one simulated population is
    itself a single draw; what is being pinned is that the correction is of the
    right magnitude and direction.
    """
    per_psu = 50
    values, weight, design, icc = _clustered_binary(
        n_strata=60, per_psu=per_psu, cluster_sd=0.8, seed=7
    )
    reps = make_replicate_weights(weight, design, n_replicates=400, random_state=8)

    w = weight.to_numpy()
    full_mean = float((w * values).sum() / w.sum())
    estimates = np.array([float((rw * values).sum() / rw.sum()) for rw in reps.weights])
    out = replicate_variance(full_mean, estimates)
    deff = design_effect(values, w, out["se"])

    theoretical = 1 + (per_psu - 1) * icc
    assert icc > 0.01, f"the simulated population is not clustered (ICC {icc:.4f})"
    assert 0.5 * theoretical < deff < 2.0 * theoretical, (
        f"design effect {deff:.2f} is not near the theoretical {theoretical:.2f} "
        f"(ICC {icc:.4f})"
    )
    assert deff > 1.5, "replicate variance is not capturing clustering at all"


def test_independent_rows_give_a_design_effect_near_one():
    """The control: with no clustering the correction must not invent variance."""
    values, weight, design, icc = _clustered_binary(
        n_strata=60, per_psu=50, cluster_sd=0.0, seed=9
    )
    reps = make_replicate_weights(weight, design, n_replicates=400, random_state=10)

    w = weight.to_numpy()
    full_mean = float((w * values).sum() / w.sum())
    estimates = np.array([float((rw * values).sum() / rw.sum()) for rw in reps.weights])
    deff = design_effect(values, w, replicate_variance(full_mean, estimates)["se"])

    assert abs(icc) < 0.02, f"control population should be unclustered (ICC {icc:.4f})"
    assert 0.5 < deff < 1.8, f"design effect {deff:.2f} should be near 1 without clustering"


def test_design_effect_refuses_a_non_binary_outcome():
    """It silently returned ~8700 for a mean-zero continuous variable before."""
    with pytest.raises(ValueError, match="proportion"):
        design_effect(np.array([0.3, -1.2, 2.0]), np.ones(3), design_se=0.1)


def test_as_frame_is_aligned_to_the_original_index():
    weight, design = _design(n_strata=3, psu_per_stratum=2, per_psu=4)
    weight.index = pd.Index(range(100, 100 + len(weight)))
    design.index = weight.index

    reps = make_replicate_weights(weight, design, n_replicates=5, random_state=11)
    frame = reps.as_frame()

    assert frame.shape == (len(weight), 5)
    assert frame.index.equals(weight.index)


def test_design_effect_components_multiply_to_the_total():
    """The decomposition must be a decomposition, not three unrelated numbers."""
    rng = np.random.default_rng(12)
    values = rng.binomial(1, 0.08, size=5000).astype(float)
    weight = rng.lognormal(0, 0.6, size=5000)

    parts = design_effect_components(values, weight, design_se=0.01)
    assert parts["weighting"] * parts["clustering"] == pytest.approx(
        parts["total"], rel=1e-9
    )


def test_design_effect_matches_the_projects_taylor_convention():
    """Same SRS reference as src/analysis/survey.taylor_proportion.

    The two estimators are quoted side by side in the docs, so they have to be
    measured against the same yardstick. This pins the definition to p(1-p)/n
    with the unweighted n.
    """
    values = np.concatenate([np.ones(80), np.zeros(920)])
    weight = np.ones(1000)
    p = values.mean()
    srs_se = np.sqrt(p * (1 - p) / 1000)

    # An estimator exactly as precise as SRS has a design effect of 1.
    assert design_effect(values, weight, srs_se) == pytest.approx(1.0)
    # Twice the standard error is four times the variance.
    assert design_effect(values, weight, 2 * srs_se) == pytest.approx(4.0)


def test_equal_weights_cost_nothing_in_the_weighting_component():
    values = np.concatenate([np.ones(100), np.zeros(900)])
    parts = design_effect_components(values, np.ones(1000), design_se=0.01)

    assert parts["weighting"] == pytest.approx(1.0)
    assert parts["effective_n"] == pytest.approx(1000.0)
