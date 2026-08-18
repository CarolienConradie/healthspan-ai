"""Full metric suite and comparison plots on the held-out test split.

Metrics: ROC-AUC, PR-AUC, precision, recall, F1, accuracy, balanced accuracy,
Brier. Produces a model-comparison table and ROC/PR/calibration plots.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.models import threshold
from src.models.splits import RANDOM_STATE
from src.models.train import ARTIFACT_DIR, _model
from src.models.uncertainty import bootstrap_ci, delong_test
from src.utils.paths import figures_dir, model_cards_dir

MODELS = ("logistic", "random_forest", "lightgbm")
FIG_DIR = figures_dir()
MODEL_CARD_DIR = model_cards_dir()


def _metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    w: np.ndarray | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict:
    """Survey-weighted ranking metrics with bootstrap CIs, plus operating points.

    Ranking metrics (ROC-AUC, PR-AUC, Brier) do not depend on a threshold and
    are reported with 95% percentile-bootstrap intervals. Threshold-dependent
    metrics are reported per operating point, because at 9% prevalence the
    choice of cut-off matters more than the choice of model.
    """
    out = {
        "roc_auc": bootstrap_ci(y_true, y_prob, roc_auc_score, w),
        "pr_auc": bootstrap_ci(y_true, y_prob, average_precision_score, w),
        "brier": bootstrap_ci(y_true, y_prob, brier_score_loss, w),
    }
    if thresholds:
        out["operating_points"] = {
            label: threshold.operating_point(y_true, y_prob, value, w)
            for label, value in thresholds.items()
        }
    return out


def evaluate_all() -> dict:
    """Score every saved model on the shared held-out test set.

    Thresholds are selected on the training split (never the test split) by
    re-scoring the fitted pipeline on the training rows.
    """
    y_test = np.load(ARTIFACT_DIR / "y_test.npy")
    y_train = np.load(ARTIFACT_DIR / "y_train.npy")
    w_test = np.load(ARTIFACT_DIR / "w_test.npy")
    w_train = np.load(ARTIFACT_DIR / "w_train.npy")
    X_train = pd.read_parquet(ARTIFACT_DIR / "X_train.parquet")

    results: dict = {}
    probs: dict[str, np.ndarray] = {}
    for name in MODELS:
        prob_test = np.load(ARTIFACT_DIR / f"{name}_test_prob.npy")
        probs[name] = prob_test
        # Out-of-fold training probabilities, not resubstitution. A model that
        # overfits its training rows (LightGBM here) produces overconfident
        # in-sample scores, and a threshold read off them does not transfer:
        # picking on resubstitution gave LightGBM 0.40 test sensitivity against
        # an 0.80 target. Cross-validated probabilities fix that.
        prob_train = cross_val_predict(
            _model(name),
            X_train,
            y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            method="predict_proba",
            n_jobs=-1,
            params={"clf__sample_weight": w_train},
        )[:, 1]
        chosen = threshold.select(y_train, prob_train, w_train)
        results[name] = _metrics(y_test, prob_test, w_test, chosen)
        results[name]["thresholds_selected_on_train"] = chosen

    # Pairwise DeLong on the shared test rows: are these models actually
    # distinguishable, or does the AUC ordering fall inside the noise?
    comparisons = {}
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1 :]:
            comparisons[f"{a}_vs_{b}"] = delong_test(y_test, probs[a], probs[b])
    results["_delong"] = comparisons
    results["_prevalence"] = {
        "unweighted": float(y_test.mean()),
        "weighted": float(np.average(y_test, weights=w_test)),
    }
    return results


def save_confusion(
    y_true: np.ndarray, y_prob: np.ndarray, name: str, threshold_value: float, label: str
) -> Path:
    """Confusion matrix at the chosen operating point.

    Plotted at the screening threshold rather than 0.5: at 9% prevalence the
    0.5 matrix is dominated by true negatives and hides whether the model
    recovers any cases at all.
    """
    y_pred = (y_prob >= threshold_value).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Not elevated", "Elevated"],
        yticklabels=["Not elevated", "Elevated"],
    )
    plt.title(f"Confusion matrix — {name}\n{label} (threshold {threshold_value:.3f})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    path = FIG_DIR / f"confusion_{name}.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_roc(y_true: np.ndarray, probs: dict[str, np.ndarray]) -> Path:
    plt.figure(figsize=(6, 6))
    for name, y_prob in probs.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves — held-out test")
    plt.legend(loc="lower right")
    path = FIG_DIR / "roc_curves.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_pr(y_true: np.ndarray, probs: dict[str, np.ndarray]) -> Path:
    plt.figure(figsize=(6, 6))
    for name, y_prob in probs.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        plt.plot(recall, precision, label=f"{name} (PR-AUC {ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curves — held-out test")
    plt.legend(loc="upper right")
    path = FIG_DIR / "pr_curves.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_calibration(y_true: np.ndarray, probs: dict[str, np.ndarray]) -> Path:
    plt.figure(figsize=(6, 6))
    for name, y_prob in probs.items():
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
        plt.plot(mean_pred, frac_pos, marker="o", label=name)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title("Calibration curves — held-out test")
    plt.legend(loc="lower right")
    path = FIG_DIR / "calibration_curves.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def _flat_table(results: dict) -> pd.DataFrame:
    """Headline table: ranking metrics with CIs plus the screening operating point."""
    rows = {}
    for name in MODELS:
        r = results[name]
        op = r["operating_points"]["target_sensitivity"]
        rows[name] = {
            "roc_auc": r["roc_auc"]["point"],
            "roc_auc_lo": r["roc_auc"]["lo"],
            "roc_auc_hi": r["roc_auc"]["hi"],
            "pr_auc": r["pr_auc"]["point"],
            "brier": r["brier"]["point"],
            "threshold": op["threshold"],
            "sensitivity": op["sensitivity"],
            "specificity": op["specificity"],
            "ppv": op["ppv"],
            "flagged_rate": op["flagged_rate"],
        }
    table = pd.DataFrame(rows).T
    table.index.name = "model"
    return table


def main() -> None:
    y_true = np.load(ARTIFACT_DIR / "y_test.npy")
    probs = {name: np.load(ARTIFACT_DIR / f"{name}_test_prob.npy") for name in MODELS}

    results = evaluate_all()
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    table = _flat_table(results)
    (ARTIFACT_DIR / "metrics.csv").write_text(table.to_csv())

    for name in MODELS:
        chosen = results[name]["thresholds_selected_on_train"]["target_sensitivity"]
        save_confusion(y_true, probs[name], name, chosen, "screening operating point")
    plot_roc(y_true, probs)
    plot_pr(y_true, probs)
    plot_calibration(y_true, probs)

    print(table.round(4).to_string())
    print("\nDeLong comparisons (same held-out rows):")
    for pair, d in results["_delong"].items():
        verdict = "distinguishable" if d["p_value"] < 0.05 else "NOT distinguishable"
        print(f"  {pair:32s} dAUC={d['difference']:+.4f}  p={d['p_value']:.4f}  {verdict}")


if __name__ == "__main__":
    main()
