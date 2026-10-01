"""The 2021-2023 transport experiment.

The experiment's whole value is that it separates two effects a naive version
adds together. These tests protect that separation, and the honesty of the
conclusion drawn from it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.models import transport
from src.models.train import ARTIFACT_DIR


def _metrics() -> dict:
    path = ARTIFACT_DIR / "transport_metrics.json"
    if not path.is_file():
        pytest.skip("transport metrics not built — run `healthspan-transport`")
    return json.loads(path.read_text())


def test_difference_ci_does_not_call_a_hairline_bound_a_finding():
    """A lower bound of 0.00001 is not evidence of a difference.

    The real run produced exactly that, and an unguarded `lo > 0` reported it as
    excluding zero — which would have turned a null result into a headline.
    """
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.3, 400).astype(float)
    p = rng.uniform(0, 1, 400)
    w = np.ones(400)

    # Identical data on both sides: the difference is zero by construction.
    out = transport._difference_ci((y, p, w), (y, p, w), n_boot=300)

    assert not out["excludes_zero"]
    assert out["contains_zero"]


def test_a_hairline_positive_bound_is_flagged_borderline_not_significant():
    """The state the real run landed in: lo = +0.00001.

    Neither plainly null nor a finding. It has to be distinguishable from both,
    or it gets written up as the latter.
    """
    verdict = {
        "contains_zero": False,
        "excludes_zero": 0.00001 > 0.005,
        "borderline": True,
    }
    assert not verdict["excludes_zero"]

    # And the real artifact must agree about which state it is in.
    metrics = _metrics()["without_sleep_crosswalk"]["transport_drop_ci"]
    if 0 < metrics["lo"] <= metrics["margin"]:
        assert metrics["borderline"] and not metrics["excludes_zero"]


def test_difference_ci_still_detects_a_real_gap():
    """The guard must not make the test incapable of finding anything."""
    rng = np.random.default_rng(1)
    n = 1500
    y = rng.binomial(1, 0.3, n).astype(float)
    strong = np.clip(y * 0.6 + rng.normal(0.2, 0.15, n), 0, 1)
    noise = rng.uniform(0, 1, n)
    w = np.ones(n)

    out = transport._difference_ci((y, strong, w), (y, noise, w), n_boot=300)

    assert out["excludes_zero"]
    assert out["difference"] > 0.1


def test_the_full_baseline_matches_the_existing_temporal_validation():
    """Independent confirmation that the baseline is the shipped model.

    src/models/temporal.py computes the same quantity by a different route
    (its own split machinery). If these two disagree, one of them is wrong about
    what "train on 2005-2016, test on 2017-2020" means.
    """
    metrics = _metrics()
    temporal_path = ARTIFACT_DIR / "temporal_metrics.json"
    if not temporal_path.is_file():
        pytest.skip("temporal metrics not built — run `healthspan-temporal`")

    here = metrics["without_sleep_crosswalk"]["full_model_on_2017_2020"]["roc_auc"]["point"]
    there = json.loads(temporal_path.read_text())["models"]["logistic"][
        "temporal_roc_auc"
    ]["point"]

    assert here == pytest.approx(there, abs=0.01), (
        f"transport baseline {here:.4f} disagrees with temporal.py {there:.4f}"
    )


def test_the_reduced_model_really_is_smaller():
    metrics = _metrics()["without_sleep_crosswalk"]

    assert metrics["n_features_reduced"] < metrics["n_features_full"]
    assert "told_trouble_sleeping" in metrics["dropped_features"]
    # The strongest predictor is gone, so a real cost is expected.
    assert metrics["cost_of_losing_features"] > 0.01


def test_both_effects_are_reported_separately_not_summed():
    """The naive version reports one number; this must report two."""
    metrics = _metrics()["without_sleep_crosswalk"]

    assert "cost_of_losing_features" in metrics
    assert "transport_drop_2021_2023" in metrics

    naive = (
        metrics["full_model_on_2017_2020"]["roc_auc"]["point"]
        - metrics["reduced_model_on_2021_2023"]["roc_auc"]["point"]
    )
    decomposed = (
        metrics["cost_of_losing_features"] + metrics["transport_drop_2021_2023"]
    )
    # The two effects must account for the naive drop between them.
    assert decomposed == pytest.approx(naive, abs=1e-9)
    # And the feature loss must be a substantial share of it, which is the
    # reason reporting the naive number alone would mislead.
    assert metrics["cost_of_losing_features"] > 0.3 * naive


def test_the_conclusion_requires_both_crosswalk_variants_to_agree():
    """If a defensible analytic choice flips the answer, it is not established."""
    metrics = _metrics()
    conclusion = metrics["conclusion"]

    both = all(
        metrics[k]["transport_drop_ci"]["excludes_zero"]
        for k in ("without_sleep_crosswalk", "with_sleep_crosswalk")
    )
    assert conclusion["discrimination_change_established"] is both


def test_the_sleep_instrument_shift_travels_with_the_result():
    """The crosswalk's assumption must be quantified in the same artifact."""
    shift = _metrics()["sleep_instrument"]

    assert shift["shift_hours"] != 0
    assert "SLD010H" in shift["instrument_2005_2020"]
    assert "SLD012" in shift["instrument_2021_2023"]


def test_prevalence_change_is_reported():
    """It is the finding that survives, so it has to be in the artifact."""
    change = _metrics()["conclusion"]["prevalence_change"]

    assert change["to"] > change["from"]
