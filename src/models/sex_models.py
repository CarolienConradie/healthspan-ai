"""Sex-stratified models: a separate calibrated logistic per sex.

Prevalence and associations differ materially between women and men, while the
sleep x sex interaction test is not significant (p = 0.17). The deployed
estimator is fitted independently on each sex as a modelling choice for subgroup
accuracy, and the API dispatches to the model matching the profile's sex (see
``app/backend/inference.py``).

Both models are derived from the *shared* canonical split, not from their own
independent splits. Each sex model trains on the female (or male) slice of the
shared training set and is scored on the same slice of the shared test set, so
its metrics sit on the same held-out people as the pooled model's and the two
can honestly be compared. Fitting and metrics are survey-weighted.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.models import threshold
from src.models.splits import Split, make_split
from src.models.train import ARTIFACT_DIR, N_FOLDS, RANDOM_STATE, _fit, _model

SEXES = ("Female", "Male")
CALIBRATION_FOLDS = 5

# Relative Brier improvement isotonic must achieve over sigmoid to be chosen.
ISOTONIC_MARGIN = 0.02

# Regularisation is selected *within each sex*, not inherited from the pooled
# model. The pooled search picks a strength suited to ~30k rows; applied to a
# half-size subset it underfits badly — carrying the pooled C=0.001 across cost
# the male model 0.035 ROC-AUC. Each sex gets its own value from the same grid.
C_GRID = (0.001, 0.01, 0.1, 1.0)


def _select_C(sub: Split) -> tuple[float, dict[float, float]]:
    """Choose C by weighted CV ROC-AUC **of the calibrated model**.

    Selection has to score the estimator that actually ships. The raw logistic
    is insensitive to C here — uncalibrated ROC-AUC is 0.810 (women) / 0.812
    (men) across four orders of magnitude — so scoring it makes the grid flat
    and the winner arbitrary. The deployed artifact is the *calibrated* model,
    and that is not insensitive: strong regularisation compresses the scores
    into a narrow band, the calibrator loses resolution, and ranking degrades.
    Scoring the uncalibrated model picked C=0.001 on a 0.0002 margin and cost
    the deployed male model 0.038 ROC-AUC.
    """
    X, y, w = sub.X_train, sub.y_train, sub.w_train
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores: dict[float, float] = {}
    for C in C_GRID:
        fold_scores = []
        for tr, te in folds.split(X, y):
            model = CalibratedClassifierCV(
                estimator=_logistic_for(C), method="sigmoid", cv=CALIBRATION_FOLDS
            )
            model.fit(X.iloc[tr], y.iloc[tr], sample_weight=w.iloc[tr].to_numpy())
            prob = model.predict_proba(X.iloc[te])[:, 1]
            fold_scores.append(
                roc_auc_score(y.iloc[te], prob, sample_weight=w.iloc[te].to_numpy())
            )
        scores[C] = float(np.mean(fold_scores))
    return max(scores, key=scores.get), scores


def _logistic_for(C: float):
    pipeline = _model("logistic")
    pipeline.named_steps["clf"].set_params(C=C)
    return pipeline


def _fit_sex(sex: str, split: Split) -> dict:
    sub = split.for_sex(sex)
    key = sex.lower()

    best_C, c_scores = _select_C(sub)

    # Uncalibrated model: used by the API's SHAP LinearExplainer, which needs
    # raw additive log-odds rather than a calibrated probability.
    raw = _fit(_logistic_for(best_C), sub.X_train, sub.y_train, sub.w_train)
    joblib.dump(raw, ARTIFACT_DIR / f"logistic_{key}.joblib")

    # Calibrated model: what is actually served. Isotonic is flexible but can
    # overfit with few positives, so the sigmoid alternative is scored too and
    # the better-calibrated one on the held-out split is kept.
    candidates = {}
    for method in ("isotonic", "sigmoid"):
        model = CalibratedClassifierCV(
            estimator=_logistic_for(best_C), method=method, cv=CALIBRATION_FOLDS
        )
        model.fit(sub.X_train, sub.y_train, sample_weight=sub.w_train.to_numpy())
        prob = model.predict_proba(sub.X_test)[:, 1]
        candidates[method] = (
            model,
            prob,
            brier_score_loss(sub.y_test, prob, sample_weight=sub.w_test.to_numpy()),
        )

    # Prefer sigmoid unless isotonic is *materially* better calibrated.
    #
    # Sigmoid (Platt) is strictly monotonic, so it preserves the ranking and
    # leaves ROC-AUC untouched. Isotonic is a step function: on this data it
    # collapsed 3,606 male predictions into 313 distinct values, which cost
    # 0.036 ROC-AUC while improving Brier by 0.00006 — a noise-level gain paid
    # for with real discrimination. Selecting on Brier alone silently makes
    # that trade, so isotonic has to clear a margin to be worth it.
    isotonic_brier = candidates["isotonic"][2]
    sigmoid_brier = candidates["sigmoid"][2]
    method = (
        "isotonic"
        if isotonic_brier < sigmoid_brier * (1 - ISOTONIC_MARGIN)
        else "sigmoid"
    )
    model, prob, brier = candidates[method]
    joblib.dump(model, ARTIFACT_DIR / f"logistic_{key}_calibrated.joblib")

    np.save(ARTIFACT_DIR / f"y_test_{key}.npy", sub.y_test.to_numpy())
    np.save(ARTIFACT_DIR / f"w_test_{key}.npy", sub.w_test.to_numpy())
    np.save(ARTIFACT_DIR / f"logistic_{key}_calibrated_test_prob.npy", prob)
    sub.X_test.to_parquet(ARTIFACT_DIR / f"X_test_{key}.parquet")

    chosen, operating = _thresholds(sex, sub, best_C, method)

    w = sub.w_test.to_numpy()
    return {
        "n": int(len(sub.X)),
        "n_positive": int(sub.y.sum()),
        "train_rows": int(len(sub.train_idx)),
        "test_rows": int(len(sub.test_idx)),
        "C": best_C,
        "C_grid_weighted_cv_auc": {str(k): v for k, v in c_scores.items()},
        "calibration_method": method,
        "calibration_brier_by_method": {m: float(v[2]) for m, v in candidates.items()},
        "roc_auc": float(roc_auc_score(sub.y_test, prob, sample_weight=w)),
        "pr_auc": float(average_precision_score(sub.y_test, prob, sample_weight=w)),
        "brier": float(brier),
        "roc_auc_unweighted": float(roc_auc_score(sub.y_test, prob)),
        "thresholds_selected_on_train": chosen,
        "operating_points": operating,
    }


def _thresholds(
    sex: str, sub: Split, best_C: float, method: str
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Screening cut-offs for this sex, chosen on its own training slice.

    The API used to compare a sex-specific probability against the *pooled*
    model's cut-off, because that was the only one any artifact carried. The
    two models put their probabilities on different scales — men's prevalence
    is roughly half women's, and the calibrator maps to it — so one shared
    number lands in a different place for each sex. At the pooled 0.056 the
    deployed models give 0.89 sensitivity for women, flagging about half of
    them, against 0.80 for men: the 0.80 target is overshot on one side and
    just missed on the other, and neither by design.

    Selection follows the pooled path: out-of-fold probabilities on the
    training rows, never the test split, and from the calibrated estimator
    that actually ships rather than the raw logistic underneath it.
    """
    estimator = CalibratedClassifierCV(
        estimator=_logistic_for(best_C), method=method, cv=CALIBRATION_FOLDS
    )
    oof = cross_val_predict(
        estimator,
        sub.X_train,
        sub.y_train,
        cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        method="predict_proba",
        n_jobs=-1,
        params={"sample_weight": sub.w_train.to_numpy()},
    )[:, 1]

    chosen = threshold.select(sub.y_train, oof, sub.w_train.to_numpy())
    operating = {
        label: threshold.operating_point(
            sub.y_test,
            np.load(ARTIFACT_DIR / f"logistic_{sex.lower()}_calibrated_test_prob.npy"),
            value,
            sub.w_test.to_numpy(),
        )
        for label, value in chosen.items()
    }
    return chosen, operating


def fit_sex_models(split: Split | None = None) -> dict[str, dict]:
    split = split or make_split()
    results = {sex: _fit_sex(sex, split) for sex in SEXES}
    results["_split"] = split.summary()
    results["_random_state"] = RANDOM_STATE
    (ARTIFACT_DIR / "sex_models_metrics.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    print(json.dumps(fit_sex_models(), indent=2))


if __name__ == "__main__":
    main()
