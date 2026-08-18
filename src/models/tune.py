"""Hyperparameter search with Optuna, tracked in MLflow.

The baseline hyperparameters in ``train.py`` are hand-picked and documented,
which is reproducible but not evidence-based. This module searches each model's
space against **survey-weighted cross-validated ROC-AUC on the training split
only** — the test split is never touched, so the held-out metrics stay honest.

Every trial is logged to MLflow (params, weighted CV AUC, fold spread) so the
search is inspectable rather than a black box that emits a magic config. The
winning parameters are written to ``artifacts/models/tuned_params.json``, which
``train.py`` picks up automatically on the next run; delete that file to fall
back to the documented baseline.

Nested CV is deliberately *not* used for the reported metrics. Selection
happens inside the training split and the final model is scored once on the
untouched test split, which gives an unbiased estimate without the cost of a
full nested loop.
"""

from __future__ import annotations

import json

import mlflow
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.splits import RANDOM_STATE, Split, make_split
from src.models.train import MODELS, N_FOLDS, _fit, _model
from src.utils.paths import artifacts_dir, model_artifacts_dir

N_TRIALS = 30
EXPERIMENT = "healthspan-hyperparameter-search"


def _suggest(trial: optuna.Trial, name: str) -> dict:
    if name == "logistic":
        return {
            "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "max_iter": 2000,
        }
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 60),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "verbose": -1,
        }
    raise ValueError(f"Unknown model: {name}")


def _weighted_cv_auc(name: str, params: dict, split: Split) -> tuple[float, float]:
    """Mean and standard deviation of weighted CV AUC on the training split."""
    X, y, w = split.X_train, split.y_train, split.w_train
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for tr, te in folds.split(X, y):
        pipeline = _model(name)
        pipeline.named_steps["clf"].set_params(**params)
        pipeline = _fit(pipeline, X.iloc[tr], y.iloc[tr], w.iloc[tr])
        prob = pipeline.predict_proba(X.iloc[te])[:, 1]
        scores.append(roc_auc_score(y.iloc[te], prob, sample_weight=w.iloc[te].to_numpy()))
    return float(np.mean(scores)), float(np.std(scores))


def tune_model(name: str, split: Split, n_trials: int = N_TRIALS) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, name)
        mean_auc, std_auc = _weighted_cv_auc(name, params, split)
        with mlflow.start_run(run_name=f"{name}-trial-{trial.number}", nested=True):
            mlflow.log_params({k: v for k, v in params.items() if v is not None})
            mlflow.log_metric("weighted_cv_auc", mean_auc)
            mlflow.log_metric("weighted_cv_auc_std", std_auc)
        trial.set_user_attr("std", std_auc)
        return mean_auc

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=name)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = dict(study.best_params)
    if name == "logistic":
        best["max_iter"] = 2000
    if name == "lightgbm":
        best["verbose"] = -1
    return {
        "params": best,
        "best_weighted_cv_auc": float(study.best_value),
        "n_trials": len(study.trials),
    }


def run(n_trials: int = N_TRIALS) -> dict:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # SQLite rather than the ./mlruns file store: MLflow 3.x put the filesystem
    # backend into maintenance mode and refuses it by default.
    tracking_dir = artifacts_dir() / "mlruns"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_dir / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)

    split = make_split()
    results: dict = {}
    tuned: dict = {}

    for name in MODELS:
        with mlflow.start_run(run_name=f"search-{name}"):
            mlflow.log_param("model", name)
            mlflow.log_param("n_trials", n_trials)
            outcome = tune_model(name, split, n_trials)
            mlflow.log_metric("best_weighted_cv_auc", outcome["best_weighted_cv_auc"])
            mlflow.log_params({f"best_{k}": v for k, v in outcome["params"].items()})
        results[name] = outcome
        tuned[name] = outcome["params"]

    (model_artifacts_dir() / "tuned_params.json").write_text(json.dumps(tuned, indent=2))
    (model_artifacts_dir() / "tuning_report.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    results = run()
    print(f"{'model':16s} {'best weighted CV AUC':>22s}  params")
    for name, r in results.items():
        print(f"{name:16s} {r['best_weighted_cv_auc']:22.4f}  {r['params']}")
    print("\nWrote tuned_params.json — rerun `healthspan-train` to use it.")
    db = artifacts_dir() / "mlruns" / "mlflow.db"
    print(f"MLflow runs: {db}")
    print(f"Inspect with: mlflow ui --backend-store-uri sqlite:///{db}")


if __name__ == "__main__":
    main()
