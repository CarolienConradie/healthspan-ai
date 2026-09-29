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


def test_delong_declares_itself_unweighted(imbalanced):
    """The comparison ignores survey weights, and the result must say so.

    Every headline metric in this project is survey-weighted, and the module
    docstring claimed both estimators here accepted weights — delong_test never
    took a sample_weight argument at all. Unlabelled, its AUCs sit beside the
    weighted table reporting different numbers for the same models, and on the
    real artifacts they order the models the other way round (weighted has
    random_forest ahead of logistic; DeLong has the reverse).

    The estimate is still the right one for "are these distinguishable" — it is
    the ordering statistic on the same held-out rows. It just is not the
    weighted AUC, so the artifact carries the flag rather than leaving a reader
    to infer it.
    """
    y, prob = imbalanced
    other = np.clip(prob + np.random.default_rng(3).normal(0, 0.05, len(prob)), 0, 1)
    result = delong_test(y, prob, other)

    assert result["weighted"] is False
    # The declaration has to be true: these are the unweighted AUCs.
    assert result["auc_a"] == pytest.approx(roc_auc_score(y, prob), abs=1e-12)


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


def test_excluded_columns_never_reach_the_feature_matrix():
    """The exclusion list must actually govern the feature allowlist.

    build_features keeps an allowlist, which is what really prevents leakage,
    while _EXCLUDED sat beside it naming the outcome, the survey weight and the
    design columns under the heading "Columns never used as features". It was
    referenced nowhere — the one occurrence in the codebase was its own
    definition — so it read as a guard while enforcing nothing. Adding
    phq_score to CONTINUOUS_COLS would have leaked the target with the list
    still sitting there looking authoritative.

    Asserting the two are disjoint is what turns the comment into a check.
    """
    from src.features.build_features import (
        _EXCLUDED,
        BINARY_COLS,
        CATEGORICAL_COLS,
        CONTINUOUS_COLS,
    )

    allowlist = set(CONTINUOUS_COLS + CATEGORICAL_COLS + BINARY_COLS)
    leaked = allowlist & _EXCLUDED
    assert not leaked, f"excluded columns present in the feature allowlist: {sorted(leaked)}"

    # The list is only meaningful if it still names the things that matter.
    assert {"phq_elevated", "phq_score", "sample_weight", "survey_psu", "survey_strata"} <= _EXCLUDED
