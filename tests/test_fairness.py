"""The fairness report must measure the model at the cut-off it ships with.

These tests pin the two properties that were missing when this report ranked
subgroups by Brier alone: that the deployed threshold is the one actually read
from the served artifact, and that a sensitivity gap is only called a gap when
the sample supports it.
"""

from __future__ import annotations

import importlib
import json

import numpy as np
import pandas as pd
import pytest

from src.models import fairness


def _reload_with_artifacts(tmp_path, monkeypatch):
    """Point the fairness module at a scratch artifacts directory."""
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    from src.utils import paths

    importlib.reload(paths)
    from src.models import train

    importlib.reload(train)
    return importlib.reload(fairness)


@pytest.fixture
def scratch_fairness(tmp_path, monkeypatch):
    module = _reload_with_artifacts(tmp_path, monkeypatch)
    yield module, tmp_path / "models"
    monkeypatch.delenv("ARTIFACTS_DIR", raising=False)
    from src.utils import paths

    importlib.reload(paths)
    from src.models import train

    importlib.reload(train)
    importlib.reload(fairness)


def _write_metrics(directory, name: str, block: str, threshold: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(
        json.dumps(
            {block: {"operating_points": {"target_sensitivity": {"threshold": threshold}}}}
        )
    )


def test_deployed_threshold_reads_the_sex_specific_artifact(scratch_fairness):
    """The report must evaluate at the cut-off the API applies for that sex."""
    module, artifacts = scratch_fairness
    _write_metrics(artifacts, "sex_models_metrics.json", "Female", 0.0769)

    assert module.deployed_threshold("Female") == pytest.approx(0.0769)


def test_deployed_threshold_falls_back_to_pooled_then_half(scratch_fairness):
    """A partially built artifact set must still produce a report."""
    module, artifacts = scratch_fairness

    # Nothing on disk at all.
    assert module.deployed_threshold("Female") == 0.5

    # Only the pooled model has published an operating point.
    _write_metrics(artifacts, "metrics.json", "logistic", 0.056)
    assert module.deployed_threshold("Female") == pytest.approx(0.056)

    # The sex-specific artifact wins once it exists.
    _write_metrics(artifacts, "sex_models_metrics.json", "Female", 0.0769)
    assert module.deployed_threshold("Female") == pytest.approx(0.0769)


def test_deployed_threshold_ignores_a_null_threshold(scratch_fairness):
    """An operating-point block without a threshold is not a threshold."""
    module, artifacts = scratch_fairness
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "sex_models_metrics.json").write_text(
        json.dumps({"Female": {"operating_points": {"target_sensitivity": {}}}})
    )

    assert module.deployed_threshold("Female") == 0.5


def test_eval_subgroup_reports_calibration_and_the_operating_point():
    """Every column the corrected report depends on must be present."""
    rng = np.random.default_rng(0)
    prob = rng.uniform(0, 0.4, size=400)
    y = rng.binomial(1, prob).astype(float)
    weight = rng.uniform(0.5, 2.0, size=400)

    record = fairness._eval_subgroup(
        y, prob, weight, np.ones(400, dtype=bool), threshold=0.1
    )

    for column in (
        "oe_ratio",
        "calibration_intercept",
        "calibration_slope",
        "sensitivity",
        "specificity",
        "ppv",
        "flagged_rate",
        "sensitivity_lo",
        "sensitivity_hi",
    ):
        assert column in record, column
    assert record["threshold"] == pytest.approx(0.1)
    assert record["sensitivity_lo"] <= record["sensitivity"] <= record["sensitivity_hi"]


def test_eval_subgroup_sensitivity_matches_the_threshold_helper():
    """The subgroup number must be the same arithmetic the threshold module does."""
    from src.models.threshold import operating_point

    rng = np.random.default_rng(1)
    prob = rng.uniform(0, 0.5, size=300)
    y = rng.binomial(1, prob).astype(float)
    weight = rng.uniform(0.5, 2.0, size=300)
    mask = np.zeros(300, dtype=bool)
    mask[:150] = True

    record = fairness._eval_subgroup(y, prob, weight, mask, threshold=0.2)
    expected = operating_point(y[mask], prob[mask], 0.2, weight[mask])

    assert record["sensitivity"] == pytest.approx(expected["sensitivity"])
    assert record["flagged_rate"] == pytest.approx(expected["flagged_rate"])


def test_eval_subgroup_without_positives_has_no_sensitivity_interval():
    """A subgroup with no cases cannot have a bootstrap interval."""
    y = np.zeros(120)
    prob = np.full(120, 0.05)
    record = fairness._eval_subgroup(
        y, prob, np.ones(120), np.ones(120, dtype=bool), threshold=0.1
    )

    assert np.isnan(record["sensitivity_lo"])
    assert np.isnan(record["sensitivity_hi"])
    assert record["warning"] is True


def _gap_table() -> pd.DataFrame:
    """Two income bands with a wide gap, plus a tiny band with a wider one."""
    return pd.DataFrame(
        [
            {
                "model": "Female",
                "subgroup": "income_group",
                "value": "<1.0",
                "sensitivity": 0.92,
                "sensitivity_lo": 0.86,
                "sensitivity_hi": 0.96,
                "flagged_rate": 0.68,
                "warning": False,
            },
            {
                "model": "Female",
                "subgroup": "income_group",
                "value": ">=4.0",
                "sensitivity": 0.45,
                "sensitivity_lo": 0.27,
                "sensitivity_hi": 0.68,
                "flagged_rate": 0.16,
                "warning": False,
            },
            {
                "model": "Female",
                "subgroup": "income_group",
                "value": "3.0-3.99",
                "sensitivity": 0.05,
                "sensitivity_lo": 0.00,
                "sensitivity_hi": 0.40,
                "flagged_rate": 0.02,
                "warning": True,
            },
            {
                "model": "Female",
                "subgroup": "overall",
                "value": "Female",
                "sensitivity": 0.78,
                "sensitivity_lo": 0.72,
                "sensitivity_hi": 0.84,
                "flagged_rate": 0.37,
                "warning": False,
            },
        ]
    )


def test_sensitivity_gap_excludes_subgroups_too_small_to_interpret():
    """A gap driven by an uninterpretable subgroup is not a finding."""
    gap = fairness.sensitivity_gap(_gap_table())

    widest = gap["widest"]
    assert widest["group"] == "Female/income_group"
    assert widest["spread"] == pytest.approx(0.47)
    assert widest["lowest"]["value"] == ">=4.0"
    assert widest["highest"]["value"] == "<1.0"


def test_sensitivity_gap_ignores_the_overall_row():
    """The overall row is a reference line, not a subgroup to compare against."""
    gap = fairness.sensitivity_gap(_gap_table())
    assert "Female/overall" not in gap["by_group"]


def test_sensitivity_gap_carries_the_flag_rate_cost():
    """Equalising sensitivity costs flag rate, so the gap must report both."""
    widest = fairness.sensitivity_gap(_gap_table())["widest"]

    assert widest["lowest"]["flagged_rate"] == pytest.approx(0.16)
    assert widest["highest"]["flagged_rate"] == pytest.approx(0.68)


def test_sensitivity_gap_is_empty_when_nothing_is_comparable():
    table = _gap_table()
    table["warning"] = True
    gap = fairness.sensitivity_gap(table)

    assert gap["by_group"] == {}
    assert gap["widest"] is None


def _threshold_table() -> pd.DataFrame:
    """Two income bands per sex, with exactly one flagged as uninterpretable."""
    rows = [
        ("Female", "<1.0", 0.9, False),
        ("Female", ">=4.0", 0.5, False),
        ("Male", "<1.0", 0.9, False),
        ("Male", ">=4.0", 0.5, True),
    ]
    table = pd.DataFrame(
        [
            {
                "model": sex,
                "subgroup": "income_group",
                "value": value,
                "n": 500,
                "sensitivity": sens,
                "sensitivity_lo": sens - 0.1,
                "sensitivity_hi": sens + 0.1,
                "flagged_rate": 0.4,
                "roc_auc": 0.8,
                "warning": warning,
            }
            for sex, value, sens, warning in rows
        ]
    )
    overall = pd.DataFrame(
        [
            {
                "model": sex,
                "subgroup": "overall",
                "value": sex,
                "n": 3000,
                "sensitivity": 0.8,
                "sensitivity_lo": 0.75,
                "sensitivity_hi": 0.85,
                "flagged_rate": 0.37,
                "roc_auc": 0.81,
                "warning": False,
            }
            for sex in ("Female", "Male")
        ]
    )
    return pd.concat([table, overall], ignore_index=True)


def _pixel_at(fig, ax, xy) -> tuple[int, int, int]:
    """The rendered colour at a point given in that axes' data coordinates."""
    from io import BytesIO

    from PIL import Image

    fig.canvas.draw()
    buffer = BytesIO()
    fig.savefig(buffer, dpi=fig.dpi, format="png")
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")
    px, py = ax.transData.transform(xy)
    return image.getpixel((int(round(px)), int(round(image.size[1] - py))))


def test_uninterpretable_subgroups_render_hollow_as_the_caption_claims():
    """The caption promises hollow markers, so the pixels must be hollow.

    matplotlib draws errorbar markers at zorder 2.1, above plot's default 2, so
    the white overlay marking uninterpretable subgroups landed *underneath* and
    every point rendered solid while the caption said otherwise. Only a pixel
    probe catches that: the artist is in the figure either way.
    """
    fig, axes = fairness._build_threshold_figure(_threshold_table())
    income_axis = axes[0][fairness.SUBGROUP_COLS.index("income_group")]

    # Male sits at +0.15 from the tick; ">=4.0" is the second band and the only
    # flagged row, at sensitivity 0.5.
    flagged = _pixel_at(fig, income_axis, (1 + 0.15, 0.5))
    solid = _pixel_at(fig, income_axis, (1 - 0.15, 0.5))

    assert flagged == (255, 255, 255), (
        f"flagged subgroup marker should be hollow (white core), got {flagged}"
    )
    assert solid != (255, 255, 255), (
        f"interpretable subgroup marker should stay filled, got {solid}"
    )
    fairness.plt.close(fig)


def test_threshold_figure_orders_income_bands_by_income():
    """A gradient the reader cannot see is not a published finding."""
    fig, axes = fairness._build_threshold_figure(_threshold_table())
    income_axis = axes[0][fairness.SUBGROUP_COLS.index("income_group")]

    labels = [t.get_text() for t in income_axis.get_xticklabels()]
    assert labels == ["<1.0", ">=4.0"], labels
    fairness.plt.close(fig)
