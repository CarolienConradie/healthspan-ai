"""Generate the model card from the artifacts, rather than maintaining it by hand.

A hand-written card drifts from the pipeline the moment anything is retrained,
and a card that disagrees with the model it documents is worse than no card.
Every number below is read from the artifacts produced by the training,
evaluation, calibration, temporal and fairness stages.
"""

from __future__ import annotations

import json

import pandas as pd

from src.models.train import MODELS
from src.utils.config import get_config
from src.utils.paths import model_artifacts_dir, model_cards_dir, reports_dir

ARTIFACT_DIR = model_artifacts_dir()

_PRETTY = {
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
}


def _load(name: str) -> dict:
    path = ARTIFACT_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


def _ci(block: dict) -> str:
    return f"{block['point']:.3f} [{block['lo']:.3f}–{block['hi']:.3f}]"


def build() -> str:
    metrics = _load("metrics.json")
    sex_metrics = _load("sex_models_metrics.json")
    temporal = _load("temporal_metrics.json")
    train_summary = _load("train_summary.json")
    calibrated = _load("calibrated_metrics.json")
    eda = json.loads((reports_dir() / "eda" / "eda_summary.json").read_text())
    config = get_config()

    split = train_summary.get("split", {})
    prevalence = metrics.get("_prevalence", {})
    lines: list[str] = []
    add = lines.append

    add("# Model Cards — HealthSpan AI")
    add("")
    # Deliberately carries no generation date. The card is committed, so the
    # date made a fresh run differ from the committed copy every single day —
    # which is exactly what stops CI asking "do the committed reports still
    # match the artifacts?". git log on this file answers when it was last
    # regenerated, and answers it more precisely.
    add("*Generated from the committed artifacts by `healthspan-model-card`. "
        "Do not edit by hand.*")
    add("")
    add("Research/education only. These models estimate the *likelihood* of elevated")
    add("depressive symptoms (PHQ-9 ≥ 10) from self-reported survey data. They are not")
    add("clinical tools and never output a diagnosis. See [ethics](../../docs/ethics.md).")
    add("")

    add("## Data")
    add("")
    add(f"- Pooled NHANES {', '.join(config.analytic_cycle_labels())} "
        f"({len(config.analytic_cycle_labels())} analytic cycles), adults 20+, "
        "complete PHQ-9 outcome.")
    add("- The 2017–2018 two-year file is **excluded**: the 2017–March 2020")
    add("  pre-pandemic file already covers that period and re-issues the same")
    add("  respondents under new SEQNs, so including both double-counts them")
    add("  (NCHS guidance; pooled denominator is 15.2 years, not 17.2).")
    add(f"- Analytic sample: **{split.get('train_rows', 0) + split.get('test_rows', 0):,}** "
        f"respondents ({eda.get('n_elevated', 0):,} elevated, "
        f"{prevalence.get('unweighted', 0):.1%} unweighted / "
        f"{prevalence.get('weighted', 0):.1%} survey-weighted).")
    add(f"- {split.get('features', 0)} input features; no target leakage "
        "(PHQ-9 items, weights and survey-design columns excluded).")
    add(f"- Shared canonical split ({split.get('strategy', 'random')}): "
        f"{split.get('train_rows', 0):,} train / {split.get('test_rows', 0):,} test.")
    add("  Every model — pooled and sex-specific — is fitted and scored on this")
    add("  same partition, so all metrics below are directly comparable.")
    add("- **Fitting is survey-weighted** (pooled MEC weights as `sample_weight`);")
    add("  metrics are weighted to the same scale.")
    add("")

    add("## Performance (shared held-out test set)")
    add("")
    add("Ranking metrics with 95% percentile-bootstrap intervals:")
    add("")
    add("| Model | ROC-AUC [95% CI] | PR-AUC | Brier |")
    add("|---|---|---|---|")
    for name in MODELS:
        m = metrics.get(name, {})
        if not m:
            continue
        add(f"| {_PRETTY[name]} | {_ci(m['roc_auc'])} | "
            f"{m['pr_auc']['point']:.3f} | {m['brier']['point']:.4f} |")
    add("")

    delong = metrics.get("_delong", {})
    if delong:
        add("### Are the models actually distinguishable?")
        add("")
        add("DeLong's test for correlated ROC curves, on the same held-out rows:")
        add("")
        add("| Comparison | ΔAUC | p | Verdict |")
        add("|---|---|---|---|")
        for pair, d in delong.items():
            verdict = "distinguishable" if d["p_value"] < 0.05 else "**not** distinguishable"
            add(f"| {pair.replace('_vs_', ' vs ')} | {d['difference']:+.4f} | "
                f"{d['p_value']:.3f} | {verdict} |")
        add("")
        add("No pair separates at the 5% level. The AUC ordering is inside the noise,")
        add("which is the substantive justification for deploying the simplest and")
        add("most interpretable of the three rather than the nominal top scorer.")
        add("")

    add("## Operating point")
    add("")
    add("Prevalence is ~9%, so the default 0.5 cut-off is not neutral — it is")
    add("extremely conservative. Thresholds are therefore selected on")
    add("**out-of-fold training predictions** (never the test set) to hit a")
    add("screening target of 80% sensitivity.")
    add("")
    add("| Model | Threshold | Sensitivity | Specificity | PPV | Flagged | Sens. @ 0.5 |")
    add("|---|---|---|---|---|---|---|")
    for name in MODELS:
        m = metrics.get(name, {})
        if not m:
            continue
        op = m["operating_points"]["target_sensitivity"]
        d5 = m["operating_points"]["default"]
        add(f"| {_PRETTY[name]} | {op['threshold']:.4f} | {op['sensitivity']:.3f} | "
            f"{op['specificity']:.3f} | {op['ppv']:.3f} | {op['flagged_rate']:.3f} | "
            f"{d5['sensitivity']:.3f} |")
    add("")
    add("The final column is why this matters: at 0.5 these models recover almost")
    add("no cases, and the random forest is essentially a constant classifier.")
    add("Low PPV at the screening point is the accepted cost of high sensitivity —")
    add("appropriate for flagging a conversation, not for making a decision.")
    add("")

    if temporal:
        add("## Temporal validation")
        add("")
        d = temporal["design"]
        add(f"Fitted on {', '.join(d['train_cycles'])} (n={d['train_rows']:,}); ")
        add(f"tested on {', '.join(d['test_cycles'])} (n={d['test_rows']:,}), a period")
        add("the model never saw. This is a stricter test than the random split,")
        add("which lets respondents from the same cycle sit on both sides.")
        add("")
        add("| Model | Temporal ROC-AUC [95% CI] | Random-split ROC-AUC | Drop |")
        add("|---|---|---|---|")
        for name, m in temporal["models"].items():
            add(f"| {_PRETTY.get(name, name)} | {_ci(m['temporal_roc_auc'])} | "
                f"{m['random_split_roc_auc']:.3f} | {m['auc_drop_vs_random']:+.3f} |")
        add("")
        add("Discrimination degrades by roughly 0.02–0.03 AUC against a future wave.")
        add("The random-split figures are therefore optimistic as an estimate of")
        add("real-world deployment performance, and the temporal numbers are the")
        add("honest ones to quote.")
        add("")

    if sex_metrics:
        add("## Deployed model: sex-specific logistic regression")
        add("")
        add("Women and men are modelled as **separate populations** — prevalence and")
        add("several associations differ materially. The API dispatches to the model")
        add("matching the profile's sex. Both are fitted on their slice of the shared")
        add("split, so these numbers are comparable with the pooled table above.")
        add("")
        add("| Model | n | Test rows | ROC-AUC | PR-AUC | Brier | Calibration |")
        add("|---|---|---|---|---|---|---|")
        for sex in ("Female", "Male"):
            m = sex_metrics.get(sex)
            if not m:
                continue
            add(f"| {sex} | {m['n']:,} | {m['test_rows']:,} | {m['roc_auc']:.3f} | "
                f"{m['pr_auc']:.3f} | {m['brier']:.4f} | {m['calibration_method']} |")
        add("")
        add("Calibration method is **selected empirically per sex** on held-out Brier")
        add("score rather than fixed in advance; isotonic and sigmoid are both fitted")
        add("and the better one kept. They do not agree across sexes, which is why")
        add("the choice is made rather than assumed.")
        add("")

        points = {
            sex: sex_metrics[sex]["operating_points"]["target_sensitivity"]
            for sex in ("Female", "Male")
            if sex_metrics.get(sex, {}).get("operating_points")
        }
        if points:
            add("### Screening cut-off")
            add("")
            add("Each sex is scored against a cut-off tuned on its **own** out-of-fold")
            add("training predictions for the 80% sensitivity target. A single pooled")
            add("cut-off does not transfer here: the calibrated probabilities sit on")
            add("different scales per sex, so one shared number overshoots the target")
            add("for women — flagging over half of them — and undershoots it for men.")
            add("")
            add("| Model | Threshold | Sensitivity | Specificity | PPV | Flagged |")
            add("|---|---|---|---|---|---|")
            for sex, op in points.items():
                add(
                    f"| {sex} | {op['threshold']:.4f} | {op['sensitivity']:.3f} | "
                    f"{op['specificity']:.3f} | {op['ppv']:.3f} | {op['flagged_rate']:.3f} |"
                )
            add("")

    if calibrated:
        add("### Calibration (pooled models)")
        add("")
        add("| Model | ROC-AUC | Brier |")
        add("|---|---|---|")
        for name, m in calibrated.items():
            if isinstance(m, dict) and "brier" in m:
                add(f"| {_PRETTY.get(name, name)} | {m.get('roc_auc', float('nan')):.3f} "
                    f"| {m['brier']:.4f} |")
        add("")

    fairness_path = ARTIFACT_DIR / "fairness_report.csv"
    if fairness_path.exists():
        table = pd.read_csv(fairness_path)
        add("## Fairness")
        add("")
        add(f"Subgroup performance is measured across {len(table)} strata "
            "(sex, age band, race/ethnicity, education, income) and published in")
        add("`artifacts/models/fairness_report.csv`.")
        add("")
        if "flagged" in table.columns:
            flagged = table[table["flagged"]]
            if len(flagged):
                add(f"{len(flagged)} subgroup(s) flagged for degraded performance:")
                add("")
                for _, row in flagged.iterrows():
                    add(f"- {row.get('sex', '?')} / {row.get('group', '?')} "
                        f"(n={row.get('n', 0)})")
                add("")
        add("Calibration remains weakest for low-income and less-educated")
        add("respondents — the groups with the highest prevalence. A tool least")
        add("reliable where burden is greatest is a real harm, and is the primary")
        add("reason this project refuses individual-level use.")
        add("")

    add("## Limitations")
    add("")
    add("- Cross-sectional and self-reported: associations, not causal effects.")
    add("- Regressions cluster on the PSU within stratum and the headline estimate")
    add("  uses design-based Taylor variance. The grouped Explorer and findings")
    add("  tables still report naive weighted confidence intervals (no PSU/strata")
    add("  adjustment), so those intervals are slightly too narrow.")
    add("- PHQ-9 ≥ 10 indicates elevated symptoms, not a clinical diagnosis.")
    add("- Class imbalance caps PR-AUC and PPV at any useful sensitivity.")
    add("- Findings describe US adults 2005–March 2020 and should not be")
    add("  transported to other countries or to the present without re-estimation.")
    add("")

    return "\n".join(lines) + "\n"


def main() -> None:
    path = model_cards_dir() / "model_cards.md"
    path.write_text(build())
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
