"""Decision-threshold selection for an imbalanced screening outcome.

Elevated depressive symptoms occur in roughly 9% of the analytic sample, so the
default 0.5 cut-off is not a neutral choice — it is a very conservative one. On
the original artifacts it produced a Random Forest that never predicted a single
positive case (recall 0.000) and a logistic regression that recovered under 8%
of cases, while all three models still reported ROC-AUC around 0.80. The ranking
was fine; the operating point was wrong.

A screening instrument is judged at an operating point chosen for its purpose.
The default here targets **80% sensitivity**: an instrument meant to flag people
for a conversation should miss few of them, and accept low precision as the
price. That trade is stated rather than hidden, and the alternatives (Youden's
J, F1-optimal, and the 0.5 default) are reported alongside it so a reader can
see the cost of each.

Thresholds are always selected on the *training* split. Choosing a cut-off on
the test set would leak it, and the resulting sensitivity would be optimistic.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve

TARGET_SENSITIVITY = 0.80


def at_target_sensitivity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target: float = TARGET_SENSITIVITY,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Largest threshold on the ROC grid that still reaches ``target`` recall.

    roc_curve returns descending thresholds (dropping intermediate ones), so
    this is the largest retained threshold at which recall first clears the
    target - a screening cut-off as tight as the curve allows. When the target
    is unreachable (above the maximum sensitivity), the smallest threshold is
    returned rather than raising.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob, sample_weight=sample_weight)
    eligible = np.flatnonzero(tpr >= target)
    if eligible.size == 0:
        return float(thresholds[-1])
    return float(thresholds[eligible[0]])


def youden_j(
    y_true: np.ndarray, y_prob: np.ndarray, sample_weight: np.ndarray | None = None
) -> float:
    """Threshold maximising sensitivity + specificity - 1."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob, sample_weight=sample_weight)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def best_f1(
    y_true: np.ndarray, y_prob: np.ndarray, sample_weight: np.ndarray | None = None
) -> float:
    """Threshold maximising F1, scanning the observed score grid."""
    grid = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, 200)))
    best, best_score = 0.5, -1.0
    for t in grid:
        pred = (y_prob >= t).astype(int)
        tp = float(np.sum((pred == 1) & (y_true == 1)))
        fp = float(np.sum((pred == 1) & (y_true == 0)))
        fn = float(np.sum((pred == 0) & (y_true == 1)))
        denom = 2 * tp + fp + fn
        score = (2 * tp / denom) if denom > 0 else 0.0
        if score > best_score:
            best, best_score = float(t), score
    return best


def operating_point(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Confusion matrix and screening metrics at one threshold."""
    pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1], sample_weight=sample_weight
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    flagged = (tp + fp) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0

    return {
        "threshold": float(threshold),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "balanced_accuracy": float((sensitivity + specificity) / 2),
        "flagged_rate": float(flagged),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def select(
    y_train: np.ndarray,
    prob_train: np.ndarray,
    w_train: np.ndarray | None = None,
    target: float = TARGET_SENSITIVITY,
) -> dict[str, float]:
    """All candidate thresholds, chosen on the training split."""
    return {
        "target_sensitivity": at_target_sensitivity(y_train, prob_train, target, w_train),
        "youden_j": youden_j(y_train, prob_train, w_train),
        "f1": best_f1(y_train, prob_train, w_train),
        "default": 0.5,
    }
