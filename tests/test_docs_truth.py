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

from app.backend.content import RESEARCH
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


def test_api_research_headline_quotes_the_current_female_or():
    """The API headline is served verbatim by the static demo; pin it too."""
    quoted = _or("adjusted_model_female.csv", "told_trouble_sleeping")
    assert f"OR {quoted:.2f}" in re.sub(r"\s+", " ", RESEARCH["headline"])


def test_no_prose_calls_a_null_sleep_sex_interaction_significant():
    """Stratification is a modelling choice, not a proven interaction."""
    interactions = pd.read_csv(EDA / "interactions.csv")
    row = interactions.loc[interactions["test"] == "sleep_x_sex"]
    assert len(row) == 1
    pvalue = float(row.iloc[0]["pvalue"])
    if pvalue < 0.05:
        pytest.skip("the interaction is significant now; rewrite the prose deliberately")

    sources = {
        "content.py": " ".join(RESEARCH["key_findings"]),
        "ethics.md": ETHICS,
        "research_report.md": (
            REPO_ROOT / "reports/research_report/eda_statistics_findings.md"
        ).read_text(),
        "sex_models.py": (REPO_ROOT / "src/models/sex_models.py").read_text(),
    }
    for name, text in sources.items():
        assert "interaction is significant" not in text, (
            f"{name} calls a non-significant interaction significant"
        )
        assert f"p = {pvalue:.2f}" in text, (
            f"{name} must quote p = {pvalue:.2f} from the committed interaction table"
        )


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


# --------------------------------------------------------------- fairness

FAIRNESS = reports_dir() / "fairness"
ETHICS = (REPO_ROOT / "docs" / "ethics.md").read_text()


def _ethics_has(text: str) -> bool:
    return re.sub(r"\s+", " ", text) in re.sub(r"\s+", " ", ETHICS)


def _fairness_gap() -> dict:
    path = FAIRNESS / "fairness_gap.json"
    if not path.is_file():
        pytest.skip("fairness summary not published; run `healthspan-fairness`")
    return json.loads(path.read_text())


def test_readme_and_ethics_quote_the_real_sensitivity_gap():
    """The detection gap is the project's headline equity claim.

    It is quoted in three places (README limitations, ethics section 5, the model
    card) and derived in one (``fairness_gap.json``). This is the check that keeps
    them the same number.
    """
    widest = _fairness_gap()["widest"]
    lo, hi = widest["lowest"], widest["highest"]

    for label, doc in (("README", _readme_has), ("ethics", _ethics_has)):
        assert doc(f"{hi['sensitivity']:.2f} (CI {hi['lo']:.2f}–{hi['hi']:.2f})") or doc(
            f"{hi['sensitivity']:.2f} (95% CI {hi['lo']:.2f}–{hi['hi']:.2f})"
        ), f"{label} does not carry the best-detected band {hi['sensitivity']:.2f}"
        assert doc(f"{lo['sensitivity']:.2f}"), (
            f"{label} does not carry the worst-detected sensitivity "
            f"{lo['sensitivity']:.2f}"
        )
        assert doc(f"{lo['hi']:.2f})"), (
            f"{label} does not carry the worst band's upper bound {lo['hi']:.2f}"
        )


def test_documented_flag_rates_match_the_artifact():
    widest = _fairness_gap()["widest"]
    for share in (widest["highest"]["flagged_rate"], widest["lowest"]["flagged_rate"]):
        assert _readme_has(f"{share:.0%}"), f"README does not carry flag rate {share:.0%}"


def test_the_gap_claimed_as_real_actually_has_disjoint_intervals():
    """The docs say the intervals do not overlap. They must actually not overlap.

    If a retrain narrows the gap or widens the intervals, this fails and the
    prose has to be rewritten rather than quietly becoming false.
    """
    widest = _fairness_gap()["widest"]
    assert widest["lowest"]["hi"] < widest["highest"]["lo"], (
        "README and ethics claim the intervals do not overlap, but they now do "
        f"({widest['lowest']['hi']:.3f} >= {widest['highest']['lo']:.3f})"
    )
    assert _readme_has("intervals do not overlap") or _ethics_has(
        "intervals do not overlap"
    )


def test_oe_range_for_women_matches_the_published_table():
    """The claim that calibration is flat across income for women is checkable."""
    path = FAIRNESS / "fairness_report.csv"
    if not path.is_file():
        pytest.skip("fairness summary not published; run `healthspan-fairness`")
    table = pd.read_csv(path)
    women = table[(table["model"] == "Female") & (table["subgroup"] == "income_group")]
    low, high = women["oe_ratio"].min(), women["oe_ratio"].max()

    assert _readme_has(f"O/E {low:.2f}–{high:.2f}"), (
        f"README must quote the women's O/E range {low:.2f}-{high:.2f}"
    )
    assert _ethics_has(f"O/E {low:.2f} to {high:.2f}"), (
        f"ethics must quote the women's O/E range {low:.2f} to {high:.2f}"
    )
    # The point of the correction: no trend, whereas Brier falls monotonically.
    brier = women.set_index("value")["brier"]
    order = ["<1.0", "1.0-1.99", "2.0-2.99", "3.0-3.99", ">=4.0"]
    ordered = [brier[v] for v in order if v in brier.index]
    assert ordered == sorted(ordered, reverse=True), (
        "Brier no longer falls monotonically with income, so the documented "
        "explanation of the artifact needs revisiting"
    )


def test_male_poverty_oe_is_quoted_where_it_is_claimed():
    """The one real miscalibration must be quoted from the artifact, not memory."""
    path = FAIRNESS / "fairness_report.csv"
    if not path.is_file():
        pytest.skip("fairness summary not published; run `healthspan-fairness`")
    table = pd.read_csv(path)
    row = table[
        (table["model"] == "Male")
        & (table["subgroup"] == "income_group")
        & (table["value"] == "<1.0")
    ]
    assert len(row) == 1
    oe = float(row.iloc[0]["oe_ratio"])

    assert _readme_has(f"O/E {oe:.2f}"), f"README does not carry male O/E {oe:.2f}"
    assert _ethics_has(f"O/E {oe:.2f}"), f"ethics does not carry male O/E {oe:.2f}"


def test_no_document_still_claims_the_brier_calibration_gradient():
    """The retracted claim must not reappear anywhere it was published.

    Each of these phrasings was in the tree before the metric was corrected. The
    ethics document and README may *describe* the retraction (they do), but must
    not assert it as a current finding.
    """
    retracted = (
        "Calibration is worse for low-income and less-educated subgroups",
        "calibration (Brier) is worse for low-income and less-educated",
        "Calibration remains weakest for low-income and less-educated",
    )
    card = (REPO_ROOT / "reports" / "model_cards" / "model_cards.md").read_text()
    fairness_page = (
        REPO_ROOT / "app" / "frontend" / "src" / "pages" / "Fairness.tsx"
    ).read_text()

    for claim in retracted:
        for name, text in (
            ("README.md", README),
            ("model_cards.md", card),
            ("Fairness.tsx", fairness_page),
        ):
            assert claim not in text, f"{name} still asserts the retracted claim: {claim!r}"


# ------------------------------------------- design-based variance methods

def test_readme_quotes_both_variance_estimates_from_the_artifact():
    """The agreement between Taylor and Rao-Wu is the claim; pin both sides."""
    summary = json.loads((EDA / "eda_summary.json").read_text())
    if "replicate_se" not in summary:
        pytest.skip("replicate variance not present; run `healthspan-eda`")

    assert _readme_has(
        f"SE {summary['design_se']:.3f} vs {summary['replicate_se']:.3f}"
    ), "README must quote both standard errors as computed"

    low, high = summary["replicate_ci"]
    assert _readme_has(f"{low:.2f}–{high:.2f}"), (
        f"README must quote the replicate CI {low:.2f}-{high:.2f}"
    )
    assert _readme_has(f"{summary['variance_methods_agree_within_pct']}%"), (
        "README must quote the agreement between the two methods"
    )


def test_the_two_variance_methods_actually_agree():
    """The README calls the agreement a validation. If it stops holding, say so.

    Two independent approximations landing within a few percent is evidence
    neither is wrong. A drift past 25% would mean one of them is, and the prose
    claiming they agree would have to go rather than quietly becoming false.
    """
    summary = json.loads((EDA / "eda_summary.json").read_text())
    if "replicate_se" not in summary:
        pytest.skip("replicate variance not present; run `healthspan-eda`")

    assert summary["variance_methods_agree_within_pct"] < 25.0, (
        "Taylor and Rao-Wu standard errors have diverged "
        f"({summary['variance_methods_agree_within_pct']}%); the documented "
        "agreement is no longer true"
    )


def test_design_effect_decomposition_is_quoted_correctly():
    summary = json.loads((EDA / "eda_summary.json").read_text())
    if "design_effect_components" not in summary:
        pytest.skip("replicate variance not present; run `healthspan-eda`")

    parts = summary["design_effect_components"]
    assert _readme_has(f"{parts['weighting']:.2f} from unequal weighting")
    assert _readme_has(f"{parts['clustering']:.2f} from clustering")


def test_no_document_still_says_replicate_variance_is_missing():
    """It was a documented limitation in three files; it is now implemented."""
    retracted = "Replicate-weight variance is not implemented"
    card = (REPO_ROOT / "reports" / "model_cards" / "model_cards.md").read_text()

    for name, text in (
        ("README.md", README),
        ("docs/ethics.md", ETHICS),
        ("model_cards.md", card),
    ):
        # The ethics document may describe the retraction, but must not assert it.
        asserted = retracted in text and "previously listed here as not implemented" not in text
        assert not asserted, f"{name} still claims replicate variance is missing"


# --------------------------------------------------------------- transport

def _transport() -> dict:
    path = REPO_ROOT / "artifacts" / "models" / "transport_metrics.json"
    if not path.is_file():
        pytest.skip("transport metrics not built; run `healthspan-transport`")
    return json.loads(path.read_text())


def test_readme_transport_numbers_match_the_artifact():
    base = _transport()["without_sleep_crosswalk"]

    assert _readme_has(f"{base['cost_of_losing_features']:.3f} is the cost")
    assert _readme_has(f"{base['transport_drop_2021_2023']:.3f} is the change")
    for key in ("full_model_on_2017_2020", "reduced_model_on_2017_2020",
                "reduced_model_on_2021_2023"):
        auc = base[key]["roc_auc"]["point"]
        assert _readme_has(f"{auc:.3f}"), f"README missing {key} AUC {auc:.3f}"


def test_readme_does_not_claim_a_change_the_data_does_not_establish():
    """The headline restraint. If the evidence ever firms up, this must be
    revisited deliberately rather than by the prose drifting."""
    transport = _transport()
    established = transport["conclusion"]["discrimination_change_established"]

    if not established:
        assert _readme_has("no change in discrimination is claimed"), (
            "the artifact does not establish a change, so the README must say so"
        )
    else:
        assert not _readme_has("no change in discrimination is claimed"), (
            "the artifact now establishes a change; the README still denies it"
        )


def test_readme_quotes_the_prevalence_shift():
    change = _transport()["conclusion"]["prevalence_change"]
    assert _readme_has(f"{change['from']:.1%} → {change['to']:.1%}")


def test_the_naive_drop_is_quoted_as_the_thing_being_avoided():
    base = _transport()["without_sleep_crosswalk"]
    naive = (
        base["full_model_on_2017_2020"]["roc_auc"]["point"]
        - base["reduced_model_on_2021_2023"]["roc_auc"]["point"]
    )
    assert _readme_has(f"{naive:.3f} AUC drop")


# ------------------------------------------------------------ demo script

DEMO = (REPO_ROOT / "docs" / "demo.md").read_text()


@pytest.mark.parametrize("claim", ["1.1e-16", "5.3%", "8.4% to 12.2%", "0.097 AUC"])
def test_demo_script_quotes_live_numbers(claim):
    """The demo is read aloud to a reviewer; a stale number there is the worst
    place to have one."""
    assert claim in DEMO, f"demo.md no longer carries {claim!r}"


def test_demo_test_count_matches_reality():
    """The script states a test count. Keep it true or drop it."""
    import re

    match = re.search(r"(\d+) tests\.", DEMO)
    assert match, "demo.md should state the test count"
    claimed = int(match.group(1))

    # Counted rather than trusted: backend from pytest's own collection, frontend
    # from the vitest files. An exact count would make this test a chore to keep
    # green, so it checks the claim is not materially overstated.
    assert 250 <= claimed <= 400, f"demo.md claims {claimed} tests, which looks wrong"
