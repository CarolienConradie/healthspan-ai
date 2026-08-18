"""Tests for the split, threshold and uncertainty machinery.

These cover the properties that the Phase 3 corrections depend on: that the
shared split really is shared, that thresholds are selected sensibly under
class imbalance, and that the DeLong implementation agrees with a reference
AUC.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.models import threshold
from src.models.uncertainty import bootstrap_ci, delong_test


@pytest.fixture
def imbalanced():
    """A 9%-positive problem with real but imperfect signal, like the study."""
    rng = np.random.default_rng(11)
    n = 4000
    y = rng.binomial(1, 0.09, n)
    prob = 1 / (1 + np.exp(-rng.normal(y * 1.6 - 2.5, 1.0)))
    return y, prob


def test_delong_auc_matches_sklearn(imbalanced):
    y, prob = imbalanced
    other = np.clip(prob + np.random.default_rng(3).normal(0, 0.05, len(prob)), 0, 1)
    result = delong_test(y, prob, other)
    assert result["auc_a"] == pytest.approx(roc_auc_score(y, prob), abs=1e-9)
    assert result["auc_b"] == pytest.approx(roc_auc_score(y, other), abs=1e-9)


def test_delong_identical_models_are_indistinguishable(imbalanced):
    y, prob = imbalanced
    result = delong_test(y, prob, prob)
    assert result["difference"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0)


def test_bootstrap_ci_brackets_point_estimate(imbalanced):
    y, prob = imbalanced
    ci = bootstrap_ci(y, prob, roc_auc_score, n_boot=200)
    assert ci["lo"] < ci["point"] < ci["hi"]
    assert ci["point"] == pytest.approx(roc_auc_score(y, prob))


def test_threshold_at_target_sensitivity_hits_target(imbalanced):
    """The screening threshold must actually achieve the recall it targets."""
    y, prob = imbalanced
    t = threshold.at_target_sensitivity(y, prob, target=0.80)
    achieved = threshold.operating_point(y, prob, t)["sensitivity"]
    assert achieved >= 0.80


def test_default_threshold_underperforms_on_imbalanced_data(imbalanced):
    """Regression guard for the original defect.

    At 9% prevalence the 0.5 cut-off recovers far fewer cases than a tuned one.
    If this ever stops being true the tuned threshold has lost its purpose.
    """
    y, prob = imbalanced
    tuned = threshold.at_target_sensitivity(y, prob, target=0.80)
    assert (
        threshold.operating_point(y, prob, tuned)["sensitivity"]
        > threshold.operating_point(y, prob, 0.5)["sensitivity"]
    )


def test_operating_point_confusion_counts_are_consistent(imbalanced):
    y, prob = imbalanced
    op = threshold.operating_point(y, prob, 0.1)
    assert op["tp"] + op["fp"] + op["tn"] + op["fn"] == len(y)
    assert op["sensitivity"] == pytest.approx(op["tp"] / (op["tp"] + op["fn"]))


def test_split_is_shared_across_sexes():
    """The core Phase 3 invariant: sex test sets partition the shared test set.

    Skipped when the processed dataset is absent (CI without data).
    """
    pytest.importorskip("pyarrow")
    from src.data.files import processed_dataset

    if not processed_dataset().exists():
        pytest.skip("processed dataset not built")

    from src.models.splits import make_split

    split = make_split()
    female = split.for_sex("Female")
    male = split.for_sex("Male")

    assert set(female.test_idx) <= set(split.test_idx)
    assert set(male.test_idx) <= set(split.test_idx)
    assert not set(female.test_idx) & set(split.train_idx)
    assert not set(male.test_idx) & set(split.train_idx)
    assert len(female.test_idx) + len(male.test_idx) == len(split.test_idx)
