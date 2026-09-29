"""The committed docs must match the committed report artifacts.

This is the one drift check that can run in CI. A full regeneration cannot:
the reports are built from the NHANES parquet and the trained models, neither
of which is committed, so CI has nothing to regenerate from. What CI *does*
have is both sides of the claim — the README and the report CSVs are in the
tree together — so it can check that every number quoted in prose still equals
the artifact it was read from.

That is the failure this catches. A previous pass found the README quoting a
male odds ratio of 5.18 against a committed 5.34, the naive confidence interval
where the text claimed design-based, and a p-value bound that was simply false.
Each came from regenerating the artifacts without re-reading the prose, and
each survived review because nothing compared the two.

Numbers that are rounded for reading are checked at the precision the README
prints them, so 3.4551 must be written 3.46 and not 3.44.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.utils.paths import REPO_ROOT, reports_dir

README = (REPO_ROOT / "README.md").read_text()
EDA = reports_dir() / "eda"


def _or(filename: str, term: str) -> float:
    table = pd.read_csv(EDA / filename)
    row = table[table["term"].str.contains(term, case=False, regex=False, na=False)]
    assert len(row) == 1, f"{term!r} matched {len(row)} rows in {filename}"
    return float(row.iloc[0]["or"])


def _readme_has(text: str) -> bool:
    # Collapse whitespace so a claim wrapped across lines still matches.
    return re.sub(r"\s+", " ", text) in re.sub(r"\s+", " ", README)


@pytest.mark.parametrize(
    ("label", "filename", "term", "quoted"),
    [
        ("trouble sleeping, women", "adjusted_model_female.csv", "told_trouble_sleeping", 3.46),
        ("trouble sleeping, men", "adjusted_model_male.csv", "told_trouble_sleeping", 5.34),
        ("income, women", "adjusted_model_female.csv", "poverty_income_ratio", 0.85),
        ("income, men", "adjusted_model_male.csv", "poverty_income_ratio", 0.83),
        ("condition count, women", "adjusted_model_female.csv", "condition_count", 1.23),
        ("condition count, men", "adjusted_model_male.csv", "condition_count", 1.34),
        ("physical activity, women", "adjusted_model_female.csv", "pa_any_active", 0.69),
        ("physical activity, men", "adjusted_model_male.csv", "pa_any_active", 0.74),
        ("uninsured, women", "adjusted_model_female.csv", "health_insurance", 1.20),
        ("uninsured, men", "adjusted_model_male.csv", "health_insurance", 1.37),
    ],
)
def test_readme_odds_ratios_match_the_artifacts(label, filename, term, quoted):
    """Each odds ratio in the README equals its artifact, rounded as printed."""
    actual = _or(filename, term)
    assert round(actual, 2) == quoted, (
        f"{label}: artifact says {actual:.4f} (-> {actual:.2f}), README quotes {quoted}"
    )
    assert _readme_has(f"{quoted:.2f}"), f"{label}: {quoted} no longer appears in README.md"


def test_readme_prevalence_matches_the_design_based_summary():
    """The headline prevalence and its interval come from eda_summary.json.

    The interval must be the design-based one. The README quoted
    prevalence_ci_naive for a while, beside a sentence claiming Taylor
    linearization — the two live in the same file under different keys.
    """
    summary = json.loads((EDA / "eda_summary.json").read_text())

    assert round(summary["weighted_prevalence_pct"], 1) == 7.8
    assert round(summary["prevalence_female_pct"], 1) == 9.8
    assert round(summary["prevalence_male_pct"], 1) == 5.7

    low, high = summary["prevalence_ci"]
    assert _readme_has(f"CI {low:.2f}–{high:.2f}"), (
        f"README must quote the design-based CI {low:.2f}-{high:.2f}, not the "
        f"naive {summary['prevalence_ci_naive']}"
    )
    naive_low, naive_high = summary["prevalence_ci_naive"]
    assert not _readme_has(f"CI {naive_low:.2f}–{naive_high:.2f}"), (
        "README quotes the naive interval"
    )

    # The README states the held-out size rather than the pooled totals, so
    # that is what is checked against the artifact here.
    assert summary["n_respondents"] == 43412
    assert summary["n_analytic_outcome"] == 37191

    split = json.loads(
        (REPO_ROOT / "artifacts" / "models" / "sex_models_metrics.json").read_text()
    )["_split"] if (REPO_ROOT / "artifacts" / "models" / "sex_models_metrics.json").is_file() else None
    if split is not None:
        assert _readme_has(f"n = {split['test_rows']:,}"), (
            f"README test-set size does not match the split ({split['test_rows']:,})"
        )


def test_readme_treatment_gap_matches_the_artifact():
    gap = json.loads((EDA / "treatment_gap.json").read_text())
    assert _readme_has(f"{gap['untreated_share']}% of adults with elevated symptoms")
    widest = gap["widest_disparity"]
    assert _readme_has(f"{widest['highest']['coverage']}% of insured")
    assert _readme_has(f"{widest['lowest']['coverage']}% of")


def test_readme_model_table_matches_metrics():
    """The benchmark table is quoted to three decimals from metrics.json."""
    metrics_path = Path(REPO_ROOT / "artifacts" / "models" / "metrics.json")
    if not metrics_path.is_file():
        pytest.skip("metrics.json is not committed; regenerate with healthspan-evaluate")
    metrics = json.loads(metrics_path.read_text())
    for name in ("logistic", "random_forest", "lightgbm"):
        roc = metrics[name]["roc_auc"]
        assert _readme_has(
            f"{roc['point']:.3f} [{roc['lo']:.3f}–{roc['hi']:.3f}]"
        ), f"{name}: README does not carry {roc['point']:.3f} [{roc['lo']:.3f}-{roc['hi']:.3f}]"
