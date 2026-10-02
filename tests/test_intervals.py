"""Design-based prediction intervals.

The failure these guard against is not a crash. A prediction interval that is
built the wrong way still returns two numbers in the right order, and the only
symptom is that it quietly describes a different model than the one being
served — which is exactly what the first version of this did.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.intervals import ReplicateModels, interval_for


def _models(n: int = 200, spread: float = 0.3, seed: int = 0) -> ReplicateModels:
    """Replicates whose coefficients vary around a common centre."""
    rng = np.random.default_rng(seed)
    return ReplicateModels(
        coef=rng.normal(0.5, spread, size=(n, 3)),
        intercept=rng.normal(-2.0, spread, size=n),
        platt_a=np.ones(n),
        platt_b=np.zeros(n),
    )


def test_interval_contains_the_served_point_by_construction():
    """The bug that motivated the rewrite.

    A percentile interval over the replicates put the served probability at the
    62nd percentile of its own spread on average, and past the upper bound for
    some profiles. Taking the variance about the served estimate instead makes
    containment structural, not a coincidence.
    """
    models = _models()
    row = np.array([1.0, 0.5, -0.2])

    for point in (0.01, 0.05, 0.2, 0.5, 0.9):
        lo, hi = interval_for(models, row, point)
        assert lo <= point <= hi, f"{point} escaped [{lo}, {hi}]"


def test_interval_stays_inside_zero_and_one():
    """Log-odds arithmetic is what keeps a wide interval from leaving (0, 1)."""
    models = _models(spread=3.0)
    row = np.array([2.0, 2.0, 2.0])

    lo, hi = interval_for(models, row, 0.02)
    assert 0.0 < lo < hi < 1.0


def test_a_wider_replicate_spread_gives_a_wider_interval():
    row = np.array([1.0, 0.5, -0.2])
    tight = interval_for(_models(spread=0.05), row, 0.1)
    loose = interval_for(_models(spread=0.6), row, 0.1)

    assert (loose[1] - loose[0]) > (tight[1] - tight[0])


def test_identical_replicates_give_a_degenerate_interval():
    """No sampling variability means no width — not a default guess."""
    models = ReplicateModels(
        coef=np.tile([0.5, 0.5, 0.5], (50, 1)),
        intercept=np.full(50, -2.0),
        platt_a=np.ones(50),
        platt_b=np.zeros(50),
    )
    row = np.array([1.0, 1.0, 1.0])
    point = float(models.predict_proba(row)[0])

    lo, hi = interval_for(models, row, point)
    assert hi - lo == pytest.approx(0.0, abs=1e-9)


def test_interval_is_symmetric_on_the_log_odds_scale():
    """Which is what makes it asymmetric, correctly, on the probability scale."""
    models = _models()
    row = np.array([1.0, 0.5, -0.2])
    point = 0.1

    lo, hi = interval_for(models, row, point)
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731

    assert logit(hi) - logit(point) == pytest.approx(logit(point) - logit(lo), rel=1e-6)
    # On the probability scale the upper arm is the longer one near a low rate.
    assert (hi - point) > (point - lo)


def test_level_widens_the_interval():
    models = _models()
    row = np.array([1.0, 0.5, -0.2])
    narrow = interval_for(models, row, 0.1, level=0.80)
    wide = interval_for(models, row, 0.1, level=0.99)

    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_variance_is_taken_about_the_served_point_not_the_replicate_mean():
    """Pin the estimator itself.

    If the implementation silently switched to the replicate mean, an interval
    around a point far from that mean would shrink. Here the served point is
    deliberately offset from the replicate centre: the width must grow, because
    the disagreement is part of the design-based variance.
    """
    models = _models(spread=0.1)
    row = np.array([1.0, 0.5, -0.2])
    centre = float(np.median(models.predict_proba(row)))

    at_centre = interval_for(models, row, centre)
    offset = interval_for(models, row, centre * 2.5)

    assert (offset[1] - offset[0]) > (at_centre[1] - at_centre[0])


def test_predict_proba_applies_the_platt_parameters():
    """Calibration varies per replicate, so it has to be carried per replicate."""
    models = ReplicateModels(
        coef=np.zeros((2, 1)),
        intercept=np.array([0.0, 0.0]),
        platt_a=np.array([1.0, 1.0]),
        platt_b=np.array([0.0, 2.0]),
    )
    probs = models.predict_proba(np.array([0.0]))

    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(1 / (1 + np.exp(-2.0)))
