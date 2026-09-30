"""Calibration metrics that compare across subgroups of different prevalence.

The central test here is ``test_brier_tracks_prevalence_where_oe_does_not``: it
constructs two subgroups that are *both perfectly calibrated* and differ only in
base rate, and pins down that Brier separates them while O/E does not. That is
the reason this module exists, so it is the behaviour most worth protecting.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

from src.models.calibration_metrics import (
    calibration_in_the_large,
    calibration_slope_intercept,
)


def _perfectly_calibrated(rate: float, n: int, seed: int) -> tuple:
    """Outcomes drawn from their own predicted probabilities.

    Predictions are spread around ``rate`` and the outcome is sampled from each
    prediction, so the model is correct by construction: any calibration metric
    should report no miscalibration regardless of ``rate``.
    """
    rng = np.random.default_rng(seed)
    p = np.clip(rng.normal(rate, rate / 3.0, size=n), 0.001, 0.999)
    y = rng.binomial(1, p).astype(float)
    return y, p


def test_perfect_calibration_gives_unit_oe_and_slope():
    y, p = _perfectly_calibrated(0.10, n=200_000, seed=1)
    out = calibration_in_the_large(y, p)

    assert out["oe_ratio"] == pytest.approx(1.0, abs=0.03)
    assert out["calibration_intercept"] == pytest.approx(0.0, abs=0.05)
    assert out["calibration_slope"] == pytest.approx(1.0, abs=0.08)


def test_brier_tracks_prevalence_where_oe_does_not():
    """The finding this module exists for.

    Two subgroups, both perfectly calibrated, differing only in prevalence. Brier
    ranks the high-prevalence group as much worse; O/E correctly reports both as
    calibrated. Ranking subgroups by Brier therefore recovers prevalence, not
    fairness.
    """
    y_high, p_high = _perfectly_calibrated(0.20, n=200_000, seed=2)
    y_low, p_low = _perfectly_calibrated(0.04, n=200_000, seed=3)

    brier_high = brier_score_loss(y_high, p_high)
    brier_low = brier_score_loss(y_low, p_low)
    oe_high = calibration_in_the_large(y_high, p_high)["oe_ratio"]
    oe_low = calibration_in_the_large(y_low, p_low)["oe_ratio"]

    # Brier says the high-prevalence group is far worse calibrated...
    assert brier_high > 2 * brier_low
    # ...while both are in fact calibrated, which O/E reports correctly.
    assert oe_high == pytest.approx(1.0, abs=0.03)
    assert oe_low == pytest.approx(1.0, abs=0.05)


def test_under_prediction_raises_oe_above_one():
    """Halving every prediction must show up as O/E near 2, not as a good Brier."""
    y, p = _perfectly_calibrated(0.10, n=100_000, seed=4)
    out = calibration_in_the_large(y, p / 2.0)

    assert out["oe_ratio"] == pytest.approx(2.0, abs=0.1)
    assert out["calibration_intercept"] > 0.4


def test_over_prediction_pushes_oe_below_one():
    y, p = _perfectly_calibrated(0.10, n=100_000, seed=5)
    out = calibration_in_the_large(y, np.clip(p * 2.0, 0, 1))

    assert out["oe_ratio"] < 0.6
    assert out["calibration_intercept"] < -0.4


def _rescale_logit(p: np.ndarray, factor: float) -> np.ndarray:
    """Squeeze (factor < 1) or stretch (factor > 1) predictions about their mean."""
    logit = np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-(logit.mean() + factor * (logit - logit.mean()))))


def test_compressed_predictions_raise_the_slope():
    """Predictions squeezed toward the mean are too flat, so the fitted slope
    must *expand* them: slope above 1, and near 1/factor."""
    y, p = _perfectly_calibrated(0.10, n=200_000, seed=6)

    slope = calibration_slope_intercept(y, _rescale_logit(p, 0.4))[1]
    assert slope > 1.3
    assert slope == pytest.approx(1 / 0.4, rel=0.25)


def test_over_extreme_predictions_lower_the_slope():
    """The overfitting signature: predictions spread too wide, slope below 1."""
    y, p = _perfectly_calibrated(0.10, n=200_000, seed=7)

    assert calibration_slope_intercept(y, _rescale_logit(p, 2.5))[1] < 0.8


def test_weights_shift_the_estimate_toward_the_upweighted_rows():
    """Survey weights must actually enter the calculation."""
    y = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.array([0.5, 0.5, 0.5, 0.5])

    balanced = calibration_in_the_large(y, p)["observed_rate"]
    tilted = calibration_in_the_large(y, p, w=np.array([1.0, 1.0, 9.0, 9.0]))[
        "observed_rate"
    ]

    assert balanced == pytest.approx(0.5)
    assert tilted == pytest.approx(0.9)


def test_single_class_subgroup_reports_nan_not_a_number():
    """A subgroup with no events has no finite slope; say so."""
    y = np.zeros(50)
    p = np.full(50, 0.1)
    out = calibration_in_the_large(y, p)

    assert out["observed_rate"] == 0.0
    assert out["oe_ratio"] == pytest.approx(0.0)
    assert np.isnan(out["calibration_slope"])
    assert np.isnan(out["calibration_intercept"])


def test_empty_subgroup_is_all_nan():
    out = calibration_in_the_large(np.array([]), np.array([]))
    assert all(np.isnan(v) for v in out.values())


def test_extreme_probabilities_stay_finite():
    """logit(0) must not leak a nan or an inf into a published table."""
    y = np.array([0.0, 1.0, 0.0, 1.0])
    p = np.array([0.0, 1.0, 0.0, 1.0])
    out = calibration_in_the_large(y, p)

    assert np.isfinite(out["oe_ratio"])
    assert np.isfinite(out["calibration_intercept"])
