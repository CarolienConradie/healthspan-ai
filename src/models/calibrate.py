"""Probability calibration with isotonic regression.

CalibratedClassifierCV cross-fits on the training split only (no test leakage),
which also corrects the conservative probability bias of tree ensembles under
class imbalance. Saves calibrated probabilities and updated model cards.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.models.train import ARTIFACT_DIR, MODELS, _model
from src.utils.paths import figures_dir

FIG_DIR = figures_dir()


def calibrate_all() -> dict[str, dict[str, float]]:
    X_tr = pd.read_parquet(ARTIFACT_DIR / "X_train.parquet")
    y_tr = np.load(ARTIFACT_DIR / "y_train.npy")
    X_te = pd.read_parquet(ARTIFACT_DIR / "X_test.parquet")
    y_te = np.load(ARTIFACT_DIR / "y_test.npy")

    results = {}
    for name in MODELS:
        pipeline = _model(name)
        calibrated = CalibratedClassifierCV(
            estimator=pipeline, method="isotonic", cv=5
        )
        calibrated.fit(X_tr, y_tr)
        joblib.dump(calibrated, ARTIFACT_DIR / f"{name}_calibrated.joblib")
        y_prob = calibrated.predict_proba(X_te)[:, 1]
        np.save(ARTIFACT_DIR / f"{name}_calibrated_test_prob.npy", y_prob)
        results[name] = {
            "roc_auc": float(roc_auc_score(y_te, y_prob)),
            "brier": float(brier_score_loss(y_te, y_prob)),
        }
    return results


def main() -> None:
    results = calibrate_all()
    (ARTIFACT_DIR / "calibrated_metrics.json").write_text(
        json.dumps(results, indent=2)
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
