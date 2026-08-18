"""SHAP explainability: global importance and local explanations.

LightGBM uses a TreeExplainer; logistic regression uses a LinearExplainer. Both
operate on preprocessor output so feature names are interpretable. Artifacts are
saved for the API and the model cards.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.models.train import ARTIFACT_DIR
from src.utils.paths import explainability_dir, figures_dir

EXPLAIN_DIR = explainability_dir()
FIG_DIR = figures_dir()
TOP_N = 20
LOCAL_EXAMPLES = 5


def _features(pipe, X_te: pd.DataFrame):
    pre = pipe.named_steps["pre"]
    X_pre = pre.transform(X_te)
    names = pre.get_feature_names_out()
    return X_pre, names


def _global_values(shap_values: np.ndarray, names) -> pd.DataFrame:
    importance = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({"feature": names, "mean_abs_shap": importance})
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def _save_global(df: pd.DataFrame, name: str) -> Path:
    path = EXPLAIN_DIR / f"global_importance_{name}.json"
    path.write_text(df.head(TOP_N).to_json(orient="records", indent=2))
    return path


def _local_shap(
    X_pre: np.ndarray, shap_values: np.ndarray, names, y_te, y_prob, n: int
) -> list[dict]:
    out = []
    for i in range(n):
        out.append(
            {
                "true": int(y_te[i]),
                "predicted_prob": round(float(y_prob[i]), 4),
                "features": [
                    {"name": str(names[j]), "value": float(X_pre[i, j]),
                     "shap": float(shap_values[i, j])}
                    for j in np.argsort(-np.abs(shap_values[i]))[:10]
                ],
            }
        )
    return out


def explain() -> None:
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_te = pd.read_parquet(ARTIFACT_DIR / "X_test.parquet")
    y_te = np.load(ARTIFACT_DIR / "y_test.npy")

    pipe_lgbm = joblib.load(ARTIFACT_DIR / "lightgbm.joblib")
    X_pre, names = _features(pipe_lgbm, X_te)
    explainer = shap.TreeExplainer(pipe_lgbm.named_steps["clf"])
    shaps = explainer.shap_values(X_pre)
    if isinstance(shaps, list):
        shaps = shaps[1]
    _save_global(_global_values(shaps, names), "lightgbm")

    plt.figure()
    shap.summary_plot(shaps, X_pre, feature_names=names, max_display=TOP_N, show=False)
    plt.title("LightGBM SHAP values")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary_lightgbm.png", dpi=150, bbox_inches="tight")
    plt.close()

    y_prob = pipe_lgbm.predict_proba(X_te)[:, 1]
    local = _local_shap(X_pre, shaps, names, y_te, y_prob, LOCAL_EXAMPLES)
    (EXPLAIN_DIR / "local_lightgbm.json").write_text(json.dumps(local, indent=2))

    pipe_logit = joblib.load(ARTIFACT_DIR / "logistic.joblib")
    X_pre_l, names_l = _features(pipe_logit, X_te)
    lr = pipe_logit.named_steps["clf"]
    lin_explainer = shap.LinearExplainer(lr, X_pre_l)
    lin_shaps = lin_explainer.shap_values(X_pre_l)
    if isinstance(lin_shaps, list):
        lin_shaps = lin_shaps[1]
    _save_global(_global_values(lin_shaps, names_l), "logistic")

    lin_importance = pd.read_json(EXPLAIN_DIR / "global_importance_logistic.json")
    (EXPLAIN_DIR / "global_importance.json").write_text(
        json.dumps(
            {
                "lightgbm": pd.read_json(
                    EXPLAIN_DIR / "global_importance_lightgbm.json"
                ).to_dict("records"),
                "logistic": lin_importance.to_dict("records"),
            },
            indent=2,
        )
    )
    print(f"Saved SHAP artifacts to {EXPLAIN_DIR} and summary plot to {FIG_DIR}")


def main() -> None:
    explain()


if __name__ == "__main__":
    main()
