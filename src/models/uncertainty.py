"""Uncertainty for model metrics: bootstrap intervals and the DeLong test.

Point estimates alone invite over-reading. A test set of ~7,400 with ~9%
positives puts a meaningful interval around every metric here, and two models
whose ROC-AUCs differ by 0.01 are usually indistinguishable. This module makes
that explicit:

* ``bootstrap_ci`` — percentile bootstrap over test rows, for any metric.
* ``delong_test`` — DeLong's test for two correlated ROC curves, which is the
  right comparison when both models are scored on the *same* held-out rows
  (as they now are, via the shared canonical split).

``bootstrap_ci`` accepts survey weights, so its intervals sit on the same
weighted scale as the headline metrics. ``delong_test`` does not: its variance
is built from per-observation placement values, and there is no unambiguous
weighted form of those. Its AUCs are therefore unweighted and will not match
the weighted headline — on the current artifacts they even order the models the
other way round. What it answers is still the right question ("are these two
distinguishable on the same rows?"), so the result carries ``weighted: False``
rather than being quietly presented as the headline figure.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats

N_BOOTSTRAP = 2000
CI_LEVEL = 0.95


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: Callable[..., float],
    sample_weight: np.ndarray | None = None,
    n_boot: int = N_BOOTSTRAP,
    level: float = CI_LEVEL,
    random_state: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap CI for a metric, resampling test rows with replacement.

    Resamples are stratified by outcome so every replicate keeps both classes;
    with ~9% positives an unstratified resample can otherwise produce a
    replicate with too few positives for the metric to be defined.
    """
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)

    values = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos, size=pos.size, replace=True),
                rng.choice(neg, size=neg.size, replace=True),
            ]
        )
        kwargs = {}
        if sample_weight is not None:
            kwargs["sample_weight"] = np.asarray(sample_weight)[idx]
        try:
            values.append(metric(y_true[idx], y_prob[idx], **kwargs))
        except ValueError:
            continue

    if not values:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan")}

    alpha = (1.0 - level) / 2.0
    point_kwargs = {"sample_weight": sample_weight} if sample_weight is not None else {}
    return {
        "point": float(metric(y_true, y_prob, **point_kwargs)),
        "lo": float(np.quantile(values, alpha)),
        "hi": float(np.quantile(values, 1.0 - alpha)),
        "n_boot": len(values),
    }


def _midrank(x: np.ndarray) -> np.ndarray:
    """Ranks with ties resolved to their midpoint (DeLong's structural function)."""
    order = np.argsort(x)
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j < len(x) - 1 and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return ranks


def _structural_components(pos: np.ndarray, neg: np.ndarray) -> tuple:
    """Per-observation AUC components (V10, V01) for one model."""
    m, n = len(pos), len(neg)
    combined = np.concatenate([pos, neg])
    tz = _midrank(combined)
    tx, ty = _midrank(pos), _midrank(neg)
    auc = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
    v10 = (tz[:m] - tx) / n
    v01 = 1.0 - (tz[m:] - ty) / m
    return auc, v10, v01


def delong_test(
    y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray
) -> dict[str, float]:
    """DeLong's test for two correlated ROC curves on the same held-out rows.

    Returns each AUC, their difference, the standard error of the difference,
    a two-sided p-value, and ``weighted: False``. A non-significant result
    means the data do not distinguish the two models — which is a finding worth
    reporting, not a failure.

    **The AUCs here are unweighted** and will differ from the survey-weighted
    figures in the metrics table: 0.8140 against 0.8159 for the logistic on the
    current artifacts. Read them as inputs to the comparison, not as the
    project's reported discrimination.
    """
    y_true = np.asarray(y_true)
    prob_a = np.asarray(prob_a)
    prob_b = np.asarray(prob_b)
    pos_mask = y_true == 1

    auc_a, v10_a, v01_a = _structural_components(prob_a[pos_mask], prob_a[~pos_mask])
    auc_b, v10_b, v01_b = _structural_components(prob_b[pos_mask], prob_b[~pos_mask])

    m, n = int(pos_mask.sum()), int((~pos_mask).sum())
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    cov = s10 / m + s01 / n

    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = float(np.sqrt(max(var_diff, 0.0)))
    diff = float(auc_a - auc_b)
    z = diff / se if se > 0 else 0.0
    return {
        "auc_a": float(auc_a),
        "auc_b": float(auc_b),
        "difference": diff,
        "se": se,
        "z": float(z),
        "p_value": float(2.0 * stats.norm.sf(abs(z))),
        # Carried on the artifact so a consumer cannot mistake these for the
        # weighted headline AUCs they sit beside in metrics.json.
        "weighted": False,
    }
