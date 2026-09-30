"""Calibration measured so that subgroups with different prevalence compare.

The Brier score is the project's original subgroup calibration metric, and it is
the wrong one for comparing subgroups. Brier is bounded by the base rate: even a
perfectly calibrated model scores a high-prevalence subgroup worse than a
low-prevalence one, because the variance of the outcome itself is larger. Ranking
subgroups by Brier therefore recovers the prevalence ordering and reports it as a
fairness finding.

This module implements the decomposition that does compare across subgroups:

* **Calibration-in-the-large** (``observed``, ``expected``, ``oe_ratio``) — does
  the model get the subgroup's *total* right? An O/E of 1.2 means 20% more cases
  occurred than the model expected, whatever the base rate is.
* **Calibration intercept** — the same question on the log-odds scale, fitting
  only an intercept with the model's own logit as a fixed offset. Zero means no
  systematic bias; positive means under-prediction.
* **Calibration slope** — regressing the outcome on the model's logit with a
  free intercept. One means the spread of predicted risk is right; below one
  means predictions are too extreme at both ends.

Together these are the Cox (1958) calibration pair, the standard way clinical
prediction models report calibration, and unlike Brier they are invariant to the
subgroup's prevalence.

Weights are survey weights throughout, because the thresholds these metrics are
evaluated at were themselves selected on weighted data.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

# Predicted probabilities reach the calibrator's floor/ceiling, and logit(0) is
# not a number we can regress on. The clip is wide enough not to touch any
# realistic prediction (the deployed models span roughly 0.002-0.9).
_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _weights(w: np.ndarray | None, n: int) -> np.ndarray:
    if w is None:
        return np.ones(n, dtype=float)
    return np.asarray(w, dtype=float)


def _neg_log_likelihood(eta: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted Bernoulli deviance, written to stay finite for large |eta|."""
    # log(1 + exp(eta)) via logaddexp keeps this stable where exp(eta) overflows.
    return float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)))


def calibration_slope_intercept(
    y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None
) -> tuple[float, float]:
    """The Cox calibration pair ``(intercept, slope)`` for these predictions.

    The intercept is fitted with the slope pinned at 1 and the model's own logit
    as an offset, which is what makes it a statement about systematic bias rather
    than a free-floating regression constant. The slope is fitted separately with
    its own intercept, as the literature defines it.

    Both fits are weighted maximum likelihood. A subgroup with one outcome class
    has no finite estimate, so ``nan`` is returned rather than a large number
    standing in for infinity.
    """
    y = np.asarray(y, dtype=float)
    w = _weights(w, y.size)
    eta = _logit(p)

    if y.size == 0 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")

    intercept = minimize(
        lambda a: _neg_log_likelihood(eta + a[0], y, w), x0=[0.0], method="BFGS"
    )
    slope_fit = minimize(
        lambda ab: _neg_log_likelihood(ab[0] + ab[1] * eta, y, w),
        x0=[0.0, 1.0],
        method="BFGS",
    )
    return float(intercept.x[0]), float(slope_fit.x[1])


def calibration_in_the_large(
    y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None
) -> dict[str, float]:
    """Observed vs expected event rate, plus the Cox calibration pair.

    ``oe_ratio`` is the headline: 1.0 is perfect calibration-in-the-large, above
    1.0 means the model under-predicts this group's burden and below 1.0 means it
    over-predicts. It is comparable across subgroups of different prevalence,
    which is precisely what the Brier score is not.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = _weights(w, y.size)

    if y.size == 0:
        nan = float("nan")
        return {
            "observed_rate": nan,
            "expected_rate": nan,
            "oe_ratio": nan,
            "calibration_intercept": nan,
            "calibration_slope": nan,
        }

    total = float(w.sum())
    observed = float((w * y).sum() / total)
    expected = float((w * p).sum() / total)
    intercept, slope = calibration_slope_intercept(y, p, w)

    return {
        "observed_rate": observed,
        "expected_rate": expected,
        # A subgroup the model expects to have no events at all cannot have a
        # ratio; reporting nan keeps it visibly absent instead of dividing by ~0
        # and publishing a huge number as a fairness finding.
        "oe_ratio": float(observed / expected) if expected > 0 else float("nan"),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }
