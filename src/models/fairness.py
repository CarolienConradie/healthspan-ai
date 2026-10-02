"""Fairness / subgroup evaluation for the deployed (sex-specific) models.

The deployed estimator is a separate calibrated logistic regression per sex (the
calibration method is chosen per sex at fit time; both currently select sigmoid —
see ``src/models/sex_models.py``). Each sex's held-out test split is scored with
that sex's own calibrated probabilities; subgroups (age, education, income) are
reported within each sex's model, with the sex model's overall performance as the
reference line. Sample sizes below interpretability thresholds are flagged.

**This report measures the model as it actually ships.** Two things it originally
did not, both of which changed the conclusion:

1. *It ranked subgroups by Brier.* Brier is bounded by the base rate, so a
   perfectly calibrated model still scores a high-prevalence subgroup worse.
   The published "calibration is worse for low-income respondents" finding was
   substantially a restatement of the prevalence gradient. Calibration-in-the-
   large (``oe_ratio``, plus the Cox intercept/slope) is prevalence-invariant and
   tells a different story: for women it is flat across income, and the real
   signal is in men. See ``src/models/calibration_metrics.py``.
2. *It used only threshold-free metrics.* The product ships a screening cut-off,
   and a single cut-off on a calibrated score necessarily yields higher
   sensitivity in higher-prevalence groups. That trade-off is the largest
   equity fact about this tool and it was invisible while fairness was measured
   on ROC-AUC alone, so the operating-point columns report it directly.

Column weighting is mixed by design and stated here because it cannot be read
off the names: ``roc_auc``, ``pr_auc`` and ``brier`` are unweighted
respondent-level metrics, kept for continuity with earlier reports. The
calibration and operating-point columns are **survey-weighted**, because the
deployed thresholds were themselves selected on weighted data, and a fairness
claim about who gets flagged has to be about the population, not the sample.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

from src.analysis.eda import AGE_BINS, AGE_LABELS, PIR_BINS, PIR_LABELS
from src.models.calibration_metrics import calibration_in_the_large
from src.models.threshold import operating_point
from src.models.train import ARTIFACT_DIR
from src.models.uncertainty import bootstrap_ci
from src.utils.paths import figures_dir, reports_dir

FIG_DIR = figures_dir()
MIN_N = 100
MIN_POSITIVES = 20
SEXES = ("Female", "Male")
SUBGROUP_COLS = ["age_group", "education", "income_group"]

# Every subgroup axis is ordered, and none of them sort that way as strings:
# "<1.0" sorts after "3.0-3.99", and education sorts alphabetically into
# nonsense. Sorting by these instead is what lets a reader see the gradient the
# report is claiming. Education follows the DMDEDUC2 codebook order in
# configs/variables.yaml.
EDUCATION_ORDER = [
    "Less than 9th grade",
    "9-11th grade",
    "High school graduate/GED",
    "Some college or AA degree",
    "College graduate or above",
]
SUBGROUP_ORDER: dict[str, list[str]] = {
    "age_group": list(AGE_LABELS),
    "education": EDUCATION_ORDER,
    "income_group": list(PIR_LABELS),
}


def ordered_values(column: str, present: list) -> list:
    """The levels of ``column`` in their natural order, then any stragglers.

    An unrecognised level is kept rather than dropped — silently losing a
    subgroup from a fairness report is the one failure mode this must not have.
    """
    order = SUBGROUP_ORDER.get(column, [])
    known = [v for v in order if v in present]
    return known + sorted(v for v in present if v not in order)

# Bootstrap replicates for the subgroup sensitivity interval. Lower than the
# project-wide 2000 because this runs for every one of ~36 subgroup rows, and
# the interval is being used to decide whether a *gap* is real rather than to
# publish a headline number to three decimals.
SENSITIVITY_BOOTSTRAP = 500


def _subgroup_tables(X: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    X = X.copy()
    X["age_group"] = pd.cut(X["age_years"], bins=AGE_BINS, labels=AGE_LABELS)
    X["income_group"] = pd.cut(
        X["poverty_income_ratio"], bins=PIR_BINS, labels=PIR_LABELS
    )
    return [(col, X) for col in SUBGROUP_COLS]


def deployed_threshold(sex: str) -> float:
    """The screening cut-off this sex's model actually ships with.

    Read from the sex model's own metrics artifact — the same file
    ``app/backend/inference.py`` reads — so the fairness report is evaluated at
    the cut-off the API applies, not at a nominal 0.5. Falls back to the pooled
    model's cut-off and finally to 0.5 so a partially built artifact set still
    produces a report.
    """
    for path, block in (
        (ARTIFACT_DIR / "sex_models_metrics.json", sex.capitalize()),
        (ARTIFACT_DIR / "metrics.json", "logistic"),
    ):
        if not path.exists():
            continue
        point = (
            json.loads(path.read_text())
            .get(block, {})
            .get("operating_points", {})
            .get("target_sensitivity")
        )
        if point and point.get("threshold") is not None:
            return float(point["threshold"])
    return 0.5


def _sensitivity_at(threshold: float):
    """A ``bootstrap_ci``-compatible metric: recall at a fixed cut-off."""

    def metric(y: np.ndarray, p: np.ndarray, sample_weight=None) -> float:
        return operating_point(y, p, threshold, sample_weight)["sensitivity"]

    return metric


def _eval_subgroup(
    y: np.ndarray,
    prob: np.ndarray,
    weight: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> dict:
    n = int(mask.sum())
    yg = y[mask]
    pg = prob[mask]
    wg = weight[mask]
    n_pos = int(yg.sum())

    auc = float(roc_auc_score(yg, pg)) if 0 < n_pos < n else np.nan
    pr = float(average_precision_score(yg, pg)) if n_pos > 0 else np.nan

    record = {
        "n": n,
        "n_positive": n_pos,
        "roc_auc": auc,
        "pr_auc": pr,
        "brier": float(brier_score_loss(yg, pg)),
    }
    record.update(calibration_in_the_large(yg, pg, wg))

    point = operating_point(yg, pg, threshold, wg)
    record.update(
        {
            "threshold": point["threshold"],
            "sensitivity": point["sensitivity"],
            "specificity": point["specificity"],
            "ppv": point["ppv"],
            "flagged_rate": point["flagged_rate"],
        }
    )

    # Whether a sensitivity *gap* between subgroups is real depends on how much
    # of it the sample supports. Without this interval the affluent subgroups —
    # the ones with both the lowest sensitivity and the fewest cases — invite
    # exactly the overclaim this report is meant to avoid.
    if 0 < n_pos < n:
        ci = bootstrap_ci(
            yg,
            pg,
            _sensitivity_at(threshold),
            sample_weight=wg,
            n_boot=SENSITIVITY_BOOTSTRAP,
        )
        record["sensitivity_lo"] = ci["lo"]
        record["sensitivity_hi"] = ci["hi"]
    else:
        record["sensitivity_lo"] = np.nan
        record["sensitivity_hi"] = np.nan

    record["warning"] = (n < MIN_N) or (n_pos < MIN_POSITIVES)
    return record


def _eval_sex(sex: str) -> tuple[pd.DataFrame, dict]:
    key = sex.lower()
    X = pd.read_parquet(ARTIFACT_DIR / f"X_test_{key}.parquet").reset_index(drop=True)
    y = np.load(ARTIFACT_DIR / f"y_test_{key}.npy")
    prob = np.load(ARTIFACT_DIR / f"logistic_{key}_calibrated_test_prob.npy")
    weight = np.load(ARTIFACT_DIR / f"w_test_{key}.npy")
    threshold = deployed_threshold(sex)

    records = []
    for col, frame in _subgroup_tables(X):
        for value, sub in frame.groupby(col, observed=True):
            mask = np.zeros(len(frame), dtype=bool)
            mask[sub.index.to_numpy()] = True
            rec = {"model": sex, "subgroup": col, "value": value}
            rec.update(_eval_subgroup(y, prob, weight, mask, threshold))
            records.append(rec)

    overall = {"model": sex, "subgroup": "overall", "value": sex}
    overall.update(
        _eval_subgroup(y, prob, weight, np.ones(len(X), dtype=bool), threshold)
    )
    records.append(overall)
    return pd.DataFrame(records), overall


def fairness_report() -> pd.DataFrame:
    tables = []
    for sex in SEXES:
        tables.append(_eval_sex(sex)[0])
    table = pd.concat(tables, ignore_index=True)
    table = table.sort_values(["subgroup", "model", "value"])
    (ARTIFACT_DIR / "fairness_report.csv").write_text(table.to_csv(index=False))
    return table


def sensitivity_gap(table: pd.DataFrame) -> dict:
    """The widest within-sex sensitivity spread at the deployed cut-off.

    This is the report's headline equity number, so it is computed once here and
    consumed by the model card rather than being re-derived (and drifting) in
    prose. Rows too small to interpret are excluded: a gap driven by a subgroup
    with 16 cases is not a finding.
    """
    usable = table[(~table["warning"]) & (table["subgroup"] != "overall")]
    gaps = {}
    for sex in SEXES:
        for col in SUBGROUP_COLS:
            rows = usable[(usable["model"] == sex) & (usable["subgroup"] == col)]
            if len(rows) < 2:
                continue
            lo = rows.loc[rows["sensitivity"].idxmin()]
            hi = rows.loc[rows["sensitivity"].idxmax()]
            gaps[f"{sex}/{col}"] = {
                "spread": float(hi["sensitivity"] - lo["sensitivity"]),
                "lowest": {
                    "value": str(lo["value"]),
                    "sensitivity": float(lo["sensitivity"]),
                    "lo": float(lo["sensitivity_lo"]),
                    "hi": float(lo["sensitivity_hi"]),
                    "flagged_rate": float(lo["flagged_rate"]),
                },
                "highest": {
                    "value": str(hi["value"]),
                    "sensitivity": float(hi["sensitivity"]),
                    "lo": float(hi["sensitivity_lo"]),
                    "hi": float(hi["sensitivity_hi"]),
                    "flagged_rate": float(hi["flagged_rate"]),
                },
            }
    widest = max(gaps.items(), key=lambda kv: kv[1]["spread"], default=None)
    return {
        "by_group": gaps,
        "widest": {"group": widest[0], **widest[1]} if widest else None,
        "threshold": {sex: deployed_threshold(sex) for sex in SEXES},
    }


def _plot(table: pd.DataFrame) -> Path:
    overall = table[table["subgroup"] == "overall"].set_index("value")["roc_auc"]
    colors = {"Female": "tab:orange", "Male": "tab:blue"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    width = 0.38
    for ax, col in zip(axes, SUBGROUP_COLS, strict=False):
        sub = table[table["subgroup"] == col]
        values = ordered_values(col, list(sub["value"].unique()))
        x = np.arange(len(values))
        for i, sex in enumerate(SEXES):
            rows = sub[sub["model"] == sex].set_index("value")
            heights = [rows.loc[v, "roc_auc"] if v in rows.index else np.nan for v in values]
            counts = [rows.loc[v, "n"] if v in rows.index else 0 for v in values]
            bar_w = np.minimum(10.0, np.array(counts) / 20.0)
            ax.bar(
                x + (i - 0.5) * width,
                heights,
                width=width * bar_w / np.maximum(bar_w.max(), 1e-9),
                color=colors[sex],
                label=f"{sex} (overall {overall.get(sex, np.nan):.3f})",
                alpha=0.85,
            )
        ax.axhline(overall["Female"], color="tab:orange", ls="--", lw=1, alpha=0.5)
        ax.axhline(overall["Male"], color="tab:blue", ls="--", lw=1, alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in values], rotation=30)
        ax.set_title(col)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].legend(fontsize=8)
    fig.suptitle("ROC-AUC of deployed sex-specific models by subgroup (bar width ~ sample size)")
    fig.tight_layout()
    path = FIG_DIR / "fairness_by_subgroup.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def _build_threshold_figure(table: pd.DataFrame):
    """The figure that shows what the shipped cut-off does to each subgroup.

    Two rows: sensitivity (with bootstrap intervals) and who gets flagged. ROC-AUC
    by subgroup — the previous figure — cannot show either, because it averages
    over every threshold except the one the product uses.
    """
    colors = {"Female": "tab:orange", "Male": "tab:blue"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey="row")

    for j, col in enumerate(SUBGROUP_COLS):
        sub = table[table["subgroup"] == col]
        values = ordered_values(col, list(sub["value"].unique()))
        x = np.arange(len(values))
        top, bottom = axes[0][j], axes[1][j]

        for i, sex in enumerate(SEXES):
            rows = sub[sub["model"] == sex].set_index("value")
            offset = (i - 0.5) * 0.3

            # rows and values are bound as defaults: this closure is rebuilt per
            # sex inside the subgroup loop, and capturing them late would draw
            # every sex with the last one's data.
            def series(field: str, rows=rows, values=values) -> np.ndarray:
                return np.array(
                    [
                        rows.loc[v, field] if v in rows.index else np.nan
                        for v in values
                    ],
                    dtype=float,
                )

            sens = series("sensitivity")
            lo, hi = series("sensitivity_lo"), series("sensitivity_hi")
            flagged = series("flagged_rate")
            warn = series("warning").astype(bool)

            top.errorbar(
                x + offset,
                sens,
                yerr=[np.clip(sens - lo, 0, None), np.clip(hi - sens, 0, None)],
                fmt="o",
                color=colors[sex],
                capsize=3,
                markersize=6,
                label=sex,
                alpha=0.9,
            )
            # Small subgroups are drawn hollow so a wide interval is not mistaken
            # for a finding. The explicit zorder matters: errorbar draws its
            # markers at 2.1, above plot's default 2, so without it the white
            # fill lands *underneath* and every marker renders solid — the
            # figure's own caption would then promise a distinction it does not
            # draw.
            if warn.any():
                top.plot(
                    (x + offset)[warn],
                    sens[warn],
                    "o",
                    mfc="white",
                    mec=colors[sex],
                    mew=1.6,
                    markersize=6,
                    zorder=3,
                )
            bottom.bar(x + offset, flagged, width=0.3, color=colors[sex], alpha=0.85)

        overall_sens = table[table["subgroup"] == "overall"].set_index("value")[
            "sensitivity"
        ]
        for sex in SEXES:
            top.axhline(overall_sens[sex], color=colors[sex], ls="--", lw=1, alpha=0.5)
        top.axhline(0.80, color="black", ls=":", lw=1.2, alpha=0.7)

        for ax in (top, bottom):
            ax.set_xticks(x)
            ax.set_xticklabels([str(v) for v in values], rotation=30)
        top.set_title(col)

    axes[0][0].set_ylabel("Sensitivity at deployed cut-off")
    axes[1][0].set_ylabel("Share of subgroup flagged")
    axes[0][0].legend(fontsize=8)
    axes[0][0].text(
        0.02,
        0.80,
        " 80% screening target",
        transform=axes[0][0].get_yaxis_transform(),
        fontsize=7,
        va="bottom",
    )
    fig.suptitle(
        "What the shipped screening cut-off does by subgroup "
        "(hollow = too small to interpret; dashed = that sex's overall)"
    )
    fig.tight_layout()
    # The axes are returned alongside the figure so a test can locate a marker
    # in data coordinates and probe the rendered pixel. Whether the hollow
    # convention the caption promises is actually drawn cannot be asserted from
    # the artist list — it renders underneath unless the zorder is right.
    return fig, axes


def _plot_at_threshold(table: pd.DataFrame) -> Path:
    fig, _ = _build_threshold_figure(table)
    path = FIG_DIR / "fairness_at_threshold.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def publish(table: pd.DataFrame, gap: dict) -> None:
    """Copy the report into ``reports/``, which is committed.

    ``artifacts/`` is git-ignored, so nothing under it can be used to check that
    the prose in the README and the ethics document still matches the numbers it
    quotes — and those numbers are exactly the ones an earlier version of this
    project got wrong. ``reports/`` is committed, so putting the fairness summary
    there lets ``tests/test_docs_truth.py`` verify the claims in CI, where
    neither the dataset nor the trained models exist.
    """
    out = reports_dir() / "fairness"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fairness_report.csv").write_text(table.to_csv(index=False))
    (out / "fairness_gap.json").write_text(json.dumps(gap, indent=2))


def main() -> None:
    table = fairness_report()
    _plot(table)
    _plot_at_threshold(table)

    gap = sensitivity_gap(table)
    (ARTIFACT_DIR / "fairness_gap.json").write_text(json.dumps(gap, indent=2))
    publish(table, gap)

    shown = [
        "model",
        "subgroup",
        "value",
        "n",
        "n_positive",
        "roc_auc",
        "brier",
        "oe_ratio",
        "sensitivity",
        "sensitivity_lo",
        "sensitivity_hi",
        "flagged_rate",
        "warning",
    ]
    print(table[shown].round(3).to_string(index=False))

    warned = table[table["warning"]]["value"].tolist()
    if warned:
        print(f"\nSubgroups too small to interpret: {warned}")

    if gap["widest"]:
        w = gap["widest"]
        print(
            f"\nWidest sensitivity spread at the deployed cut-off: {w['group']} "
            f"— {w['spread']:.2f} "
            f"({w['lowest']['value']} {w['lowest']['sensitivity']:.2f} "
            f"[{w['lowest']['lo']:.2f}-{w['lowest']['hi']:.2f}] vs "
            f"{w['highest']['value']} {w['highest']['sensitivity']:.2f} "
            f"[{w['highest']['lo']:.2f}-{w['highest']['hi']:.2f}])"
        )
