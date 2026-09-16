"""Unit tests for threshold selection and operating-point metrics.

The screening cut-off is picked on the training split at 80% sensitivity,
which makes two properties worth pinning: the chosen threshold is the highest
one that still meets the target (tighter = fewer false alarms), and every
metric degrades gracefully when a cell is empty rather than raising.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.threshold import (
    at_target_sensitivity,
    best_f1,
    operating_point,
    select,
    youden_j,
)

# Five positives sit above five negatives with distinct, ordered scores, so the
# thresholds, operating points and model-selection results below are exact.
Y_TRUE = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
Y_PROB = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])


def test_at_target_sensitivity_returns_the_highest_roc_grid_threshold_meeting_target():
    # Thresholds at 0.7+ reach exactly 0.8 sensitivity; below 0.6 all five
    # positives are flagged. sklearn's roc_curve drops intermediate thresholds
    # by default, so the retained grid is [1.0, 0.6, 0.1] and the largest
    # retained threshold meeting the 0.80 target is 0.6.
    threshold = at_target_sensitivity(Y_TRUE, Y_PROB)
    assert threshold == pytest.approx(0.6)
    assert operating_point(Y_TRUE, Y_PROB, threshold)["sensitivity"] >= 0.8
    # At the next threshold up (1.0) sensitivity drops back below the target,
    # so the returned value genuinely sits at the target's edge.
    assert operating_point(Y_TRUE, Y_PROB, 1.0)["sensitivity"] < 0.8


def test_at_target_sensitivity_guards_an_unreachable_target():
    # A target above the maximum reachable sensitivity (1.0) leaves no eligible
    # point; the function returns the smallest threshold instead of raising.
    threshold = at_target_sensitivity(Y_TRUE, Y_PROB, target=1.5)
    assert threshold <= Y_PROB.min()


def test_youden_j_maximises_sensitivity_plus_specificity_minus_one():
    assert youden_j(Y_TRUE, Y_PROB) == pytest.approx(0.6)


def test_best_f1_scans_the_score_grid():
    # Splitting at the smallest grid point above 0.5 flags all five positives
    # and no negatives, so F1 = 1.0 is reached immediately; anything in
    # (0.5, 0.6] is an equivalent optimum and the scan keeps the first.
    threshold = best_f1(Y_TRUE, Y_PROB)
    assert 0.5 < threshold <= 0.6
    assert operating_point(Y_TRUE, Y_PROB, threshold)["f1"] == pytest.approx(1.0)


def test_select_returns_every_candidate_threshold():
    picked = select(Y_TRUE, Y_PROB)
    assert set(picked) == {"target_sensitivity", "youden_j", "f1", "default"}
    assert picked["default"] == 0.5
    assert picked["target_sensitivity"] == pytest.approx(0.6)


def test_operating_point_counts_and_metrics():
    point = operating_point(Y_TRUE, Y_PROB, 0.6)
    assert point["threshold"] == 0.6
    assert point["tp"] == 5 and point["fp"] == 0 and point["fn"] == 0 and point["tn"] == 5
    assert point["sensitivity"] == pytest.approx(1.0)
    assert point["specificity"] == pytest.approx(1.0)
    assert point["ppv"] == pytest.approx(1.0)
    assert point["npv"] == pytest.approx(1.0)
    assert point["f1"] == pytest.approx(1.0)
    assert point["flagged_rate"] == pytest.approx(0.5)
    assert point["balanced_accuracy"] == pytest.approx(1.0)


def test_operating_point_survives_empty_cells():
    """All-negative data must not divide by zero.

    Metrics that are undefined read as 0 (npv as 1) rather than raising,
    leaving the response usable for a degenerate artifact set.
    """
    all_negative = np.zeros(6, dtype=int)
    scores = np.linspace(0.1, 0.9, 6)
    point = operating_point(all_negative, scores, 1.0)

    assert point["tp"] == 0 and point["fp"] == 0
    assert point["tn"] == 6 and point["fn"] == 0
    assert point["sensitivity"] == 0.0
    assert point["ppv"] == 0.0
    assert point["npv"] == 1.0
    assert point["f1"] == 0.0
    assert point["flagged_rate"] == 0.0


def test_operating_point_honours_sample_weight():
    """Weights change the confusion-matrix counts, not just proportions."""
    weights = np.ones(10)
    weights[Y_TRUE == 1] = 2.0
    point = operating_point(Y_TRUE, Y_PROB, 0.6, sample_weight=weights)

    assert point["tp"] == pytest.approx(10.0)
    assert point["fp"] == pytest.approx(0.0)
    assert point["tn"] == pytest.approx(5.0)
    assert point["fn"] == pytest.approx(0.0)
    assert point["sensitivity"] == pytest.approx(1.0)
    assert point["ppv"] == pytest.approx(1.0)
    assert point["flagged_rate"] == pytest.approx(10.0 / 15.0)
