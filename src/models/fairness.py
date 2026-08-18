"""Fairness / subgroup evaluation for the deployed (sex-specific) models.

The deployed estimator is a separate isotonic-calibrated logistic regression per
sex (see app/backend/inference.py). Each sex's held-out test split is therefore
scored with that sex's own calibrated probabilities; subgroups (age, education,
income) are reported within each sex's model, with the sex model's overall
performance as the reference line. Sample sizes below interpretability
thresholds are flagged.
"""

from __future__ import annotations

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
from src.models.train import ARTIFACT_DIR
from src.utils.paths import figures_dir

FIG_DIR = figures_dir()
MIN_N = 100
MIN_POSITIVES = 20
SEXES = ("Female", "Male")
SUBGROUP_COLS = ["age_group", "education", "income_group"]


def _subgroup_tables(X: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    X = X.copy()
    X["age_group"] = pd.cut(X["age_years"], bins=AGE_BINS, labels=AGE_LABELS)
    X["income_group"] = pd.cut(
        X["poverty_income_ratio"], bins=PIR_BINS, labels=PIR_LABELS
    )
    return [(col, X) for col in SUBGROUP_COLS]


def _eval_subgroup(y: np.ndarray, prob: np.ndarray, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    yg = y[mask]
    pg = prob[mask]
    n_pos = int(yg.sum())
    auc = float(roc_auc_score(yg, pg)) if n_pos > 0 and n_pos < n else np.nan
    pr = float(average_precision_score(yg, pg)) if n_pos > 0 else np.nan
    return {
        "n": n,
        "n_positive": n_pos,
        "roc_auc": auc,
        "pr_auc": pr,
        "brier": float(brier_score_loss(yg, pg)),
        "warning": (n < MIN_N) or (n_pos < MIN_POSITIVES),
    }


def _eval_sex(sex: str) -> tuple[pd.DataFrame, dict]:
    key = sex.lower()
    X = pd.read_parquet(ARTIFACT_DIR / f"X_test_{key}.parquet").reset_index(drop=True)
    y = np.load(ARTIFACT_DIR / f"y_test_{key}.npy")
    prob = np.load(ARTIFACT_DIR / f"logistic_{key}_calibrated_test_prob.npy")

    records = []
    for col, frame in _subgroup_tables(X):
        for value, sub in frame.groupby(col, observed=True):
            mask = np.zeros(len(frame), dtype=bool)
            mask[sub.index.to_numpy()] = True
            rec = {"model": sex, "subgroup": col, "value": value}
            rec.update(_eval_subgroup(y, prob, mask))
            records.append(rec)

    overall = {"model": sex, "subgroup": "overall", "value": sex}
    overall.update(_eval_subgroup(y, prob, np.ones(len(X), dtype=bool)))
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


def _plot(table: pd.DataFrame) -> Path:
    overall = table[table["subgroup"] == "overall"].set_index("value")["roc_auc"]
    colors = {"Female": "tab:orange", "Male": "tab:blue"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    width = 0.38
    for ax, col in zip(axes, SUBGROUP_COLS, strict=False):
        sub = table[table["subgroup"] == col]
        values = sorted(sub["value"].unique())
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


def main() -> None:
    table = fairness_report()
    _plot(table)
    warned = table[table["warning"]]["value"].tolist()
    print(table.round(3).to_string(index=False))
    if warned:
        print(f"\nSubgroups too small to interpret: {warned}")


if __name__ == "__main__":
    main()
