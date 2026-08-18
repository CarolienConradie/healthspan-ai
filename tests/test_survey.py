"""Tests for design-based variance estimation.

The Taylor linearization is checked against a hand-computed example rather than
another library: the arithmetic is short enough to do by hand, and a
known-answer test does not go stale when a dependency changes its API.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.survey import cluster_ids, has_design_columns, taylor_proportion


@pytest.fixture
def hand_computed():
    """Two strata, two PSUs each, two observations each, unit weights.

    p = 4/8 = 0.5, so z = y - 0.5 and the PSU totals are 0, +1, -1, 0.
    Each stratum contributes (2/1) * 0.5 = 1.0, giving V = 2 / 8^2 = 0.03125.
    """
    return pd.DataFrame(
        {
            "survey_strata": [1, 1, 1, 1, 2, 2, 2, 2],
            "survey_psu": [1, 1, 2, 2, 1, 1, 2, 2],
            "sample_weight": [1.0] * 8,
            "y": [1, 0, 1, 1, 0, 0, 1, 0],
        }
    )


def test_matches_hand_computed_variance(hand_computed):
    result = taylor_proportion(hand_computed, "y", scale=1.0)
    assert result.estimate == pytest.approx(0.5, abs=1e-12)
    assert result.se == pytest.approx(np.sqrt(0.03125), abs=1e-12)
    assert result.singleton_strata == 0
    assert result.n == 8


def test_point_estimate_is_weight_scale_invariant(hand_computed):
    """Rescaling every weight must not move the proportion."""
    scaled = hand_computed.assign(sample_weight=hand_computed["sample_weight"] * 137.0)
    assert taylor_proportion(scaled, "y", scale=1.0).estimate == pytest.approx(
        taylor_proportion(hand_computed, "y", scale=1.0).estimate
    )


def test_clustering_inflates_the_design_effect():
    """A design effect near 1 without clustering, and well above it with."""
    rng = np.random.default_rng(0)

    def build(clustered: bool) -> pd.DataFrame:
        rows = []
        for stratum in range(40):
            for psu in range(2):
                rate = rng.random() if clustered else 0.5
                for _ in range(25):
                    rows.append((stratum, psu, 1.0, int(rng.random() < rate)))
        return pd.DataFrame(
            rows, columns=["survey_strata", "survey_psu", "sample_weight", "y"]
        )

    independent = taylor_proportion(build(False), "y", scale=1.0).design_effect
    clustered = taylor_proportion(build(True), "y", scale=1.0).design_effect
    assert 0.6 < independent < 1.6
    assert clustered > 3 * independent


def test_singleton_strata_are_reported_not_dropped():
    frame = pd.DataFrame(
        {
            "survey_strata": [1, 1, 2, 2],
            "survey_psu": [1, 2, 1, 1],
            "sample_weight": [1.0] * 4,
            "y": [1, 0, 1, 0],
        }
    )
    assert taylor_proportion(frame, "y", scale=1.0).singleton_strata == 1


def test_cluster_ids_combine_stratum_and_psu():
    """PSU codes repeat across strata, so the label must carry both."""
    frame = pd.DataFrame({"survey_strata": [1, 2], "survey_psu": [1, 1]})
    assert len(set(cluster_ids(frame))) == 2


def test_missing_design_columns_are_detected():
    assert not has_design_columns(pd.DataFrame({"sample_weight": [1.0]}))
    with pytest.raises(ValueError, match="Design columns"):
        taylor_proportion(pd.DataFrame({"y": [1], "sample_weight": [1.0]}), "y")


def test_cluster_matches_manual_sandwich():
    """statsmodels' cluster covariance must agree with the survey sandwich.

    statsmodels warns that ``cov_type`` is "not fully supported with
    freq_weights". This checks the warning does not apply here by rebuilding the
    estimator by hand: bread @ meat @ bread, where the meat sums weighted score
    contributions within each cluster. If these ever diverge, the design-based
    standard errors in the reports are wrong and the suppression in
    ``stats.weighted_logit`` must be revisited.
    """
    import statsmodels.api as sm

    rng = np.random.default_rng(4)
    n_strata, n_psu, per_psu = 30, 2, 40
    rows = []
    for stratum in range(n_strata):
        for psu in range(n_psu):
            shift = rng.normal(0, 0.8)
            for _ in range(per_psu):
                x = rng.normal()
                prob = 1 / (1 + np.exp(-(-1.5 + 0.7 * x + shift)))
                rows.append((stratum, psu, 1.0, x, int(rng.random() < prob)))
    frame = pd.DataFrame(
        rows, columns=["survey_strata", "survey_psu", "sample_weight", "x", "y"]
    )

    X = sm.add_constant(frame[["x"]].to_numpy(dtype=float))
    y = frame["y"].to_numpy(dtype=float)
    w = frame["sample_weight"].to_numpy(dtype=float)
    groups = cluster_ids(frame)

    fitted = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit()
    prob = fitted.predict(X)

    bread = np.linalg.inv(X.T @ (X * (w * prob * (1 - prob))[:, None]))
    scores = (w * (y - prob))[:, None] * X
    meat = np.zeros((X.shape[1], X.shape[1]))
    for _, index in pd.DataFrame({"g": groups}).groupby("g").groups.items():
        total = scores[np.asarray(index)].sum(axis=0)
        meat += np.outer(total, total)
    n_clusters = len(np.unique(groups))
    manual = np.sqrt(np.diag(bread @ meat @ bread)) * np.sqrt(
        n_clusters / (n_clusters - 1)
    )

    clustered = sm.GLM(
        y, X, family=sm.families.Binomial(), freq_weights=w
    ).fit(cov_type="cluster", cov_kwds={"groups": groups})

    np.testing.assert_allclose(clustered.bse, manual, rtol=1e-3)

    # The correction must actually bite, or clustering is not being applied at
    # all. The PSU-level shift in this design moves the intercept, so that is
    # where the inflation shows. It is deliberately not asserted for the slope:
    # `x` is drawn independently within a PSU, and clustering on a covariate
    # that does not vary between clusters can legitimately *reduce* its
    # standard error rather than inflate it.
    assert clustered.bse[0] > fitted.bse[0] * 1.5
