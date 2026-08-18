"""Model training: Logistic Regression, Random Forest and LightGBM.

All models are fitted on the *shared* canonical split (``src.models.splits``)
so their metrics — and the sex-stratified models' metrics — are computed on the
same held-out people and are directly comparable.

Fitting is survey-weighted. NHANES oversamples several subgroups by design, so
an unweighted fit targets the achieved sample rather than the US adult
population. Each model receives the pooled MEC weight as ``sample_weight``;
cross-validation and evaluation weight their metrics the same way.

Hyperparameters here are the fixed, documented baseline. The tuned
configurations produced by ``src.models.tune`` are loaded automatically when
present, so this module stays reproducible with or without a tuning run.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.features.build_features import make_preprocessor
from src.models.splits import RANDOM_STATE, TEST_SIZE, Split, make_split
from src.utils.paths import model_artifacts_dir

N_FOLDS = 5
MODELS = ("logistic", "random_forest", "lightgbm")
ARTIFACT_DIR = model_artifacts_dir()

__all__ = ["ARTIFACT_DIR", "MODELS", "N_FOLDS", "RANDOM_STATE", "TEST_SIZE", "fit_all", "main"]

BASELINE_PARAMS: dict[str, dict] = {
    "logistic": {"C": 0.1, "max_iter": 2000},
    "random_forest": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 20,
    },
    "lightgbm": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 40,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "verbose": -1,
    },
}

_ESTIMATORS = {
    "logistic": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "lightgbm": LGBMClassifier,
}


def tuned_params() -> dict[str, dict]:
    """Hyperparameters from a completed tuning run, if one exists."""
    path = ARTIFACT_DIR / "tuned_params.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _model(name: str) -> Pipeline:
    params = {**BASELINE_PARAMS[name], **tuned_params().get(name, {})}
    params["random_state"] = RANDOM_STATE
    if name in ("random_forest", "lightgbm"):
        params["n_jobs"] = -1
    clf = _ESTIMATORS[name](**params)
    return Pipeline([("pre", make_preprocessor()), ("clf", clf)])


def _fit(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, w: pd.Series) -> Pipeline:
    """Fit with survey weights routed to the classifier inside the pipeline."""
    return pipeline.fit(X, y, clf__sample_weight=w.to_numpy())


def weighted_cv_auc(split: Split) -> dict[str, float]:
    """Survey-weighted 5-fold CV ROC-AUC per model, on the training split only.

    Written out rather than using ``cross_val_score`` because the weights have
    to reach both the estimator (as ``sample_weight``) and the scorer, and the
    stock scorer interface does not carry per-sample weights through.
    """
    X, y, w = split.X_train, split.y_train, split.w_train
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    from sklearn.metrics import roc_auc_score

    scores: dict[str, float] = {}
    for name in MODELS:
        fold_scores = []
        for tr, te in folds.split(X, y):
            pipeline = _fit(_model(name), X.iloc[tr], y.iloc[tr], w.iloc[tr])
            prob = pipeline.predict_proba(X.iloc[te])[:, 1]
            fold_scores.append(
                roc_auc_score(y.iloc[te], prob, sample_weight=w.iloc[te].to_numpy())
            )
        scores[name] = float(np.mean(fold_scores))
    return scores


def fit_all(split: Split | None = None) -> dict:
    """Fit every model on the shared split and persist models plus test arrays."""
    split = split or make_split()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict = {"split": split.summary()}
    for name in MODELS:
        pipeline = _fit(_model(name), split.X_train, split.y_train, split.w_train)
        joblib.dump(pipeline, ARTIFACT_DIR / f"{name}.joblib")
        prob = pipeline.predict_proba(split.X_test)[:, 1]
        np.save(ARTIFACT_DIR / f"{name}_test_prob.npy", prob)
        summary[name] = {"params": {**BASELINE_PARAMS[name], **tuned_params().get(name, {})}}

    np.save(ARTIFACT_DIR / "y_test.npy", split.y_test.to_numpy())
    np.save(ARTIFACT_DIR / "y_train.npy", split.y_train.to_numpy())
    np.save(ARTIFACT_DIR / "w_test.npy", split.w_test.to_numpy())
    np.save(ARTIFACT_DIR / "w_train.npy", split.w_train.to_numpy())
    split.X_test.to_parquet(ARTIFACT_DIR / "X_test.parquet")
    split.X_train.to_parquet(ARTIFACT_DIR / "X_train.parquet")

    summary["cv_auc"] = weighted_cv_auc(split)
    (ARTIFACT_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    print(json.dumps(fit_all(), indent=2))


if __name__ == "__main__":
    main()
