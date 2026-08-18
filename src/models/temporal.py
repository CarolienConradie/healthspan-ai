"""Temporal validation: does the model transport to a later survey wave?

The headline metrics use a random 80/20 split, which lets respondents from the
same NHANES cycle sit on both sides of the partition. That measures how well
the model generalises to *new people from the same period*, which is the easier
question and the one most portfolio projects stop at.

This module asks the harder one: fit on 2005-2016 and test on the 2017-March
2020 pre-pandemic cycle, so every test respondent is from a period the model
never saw. Degradation between the two is the honest estimate of how the model
would behave if deployed against a future wave — secular drift in prevalence,
questionnaire administration and population composition all count against it
here, as they would in reality.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.models.splits import make_split
from src.models.train import MODELS, _fit, _model
from src.models.uncertainty import bootstrap_ci
from src.utils.paths import model_artifacts_dir

ARTIFACT_DIR = model_artifacts_dir()


def evaluate_temporal() -> dict:
    """Fit on earlier cycles, score on the held-out most recent cycle."""
    random_split = make_split("random")
    temporal_split = make_split("temporal")

    results: dict = {
        "design": {
            "train_cycles": sorted(
                temporal_split.cycle.loc[temporal_split.train_idx].unique().tolist()
            ),
            "test_cycles": sorted(
                temporal_split.cycle.loc[temporal_split.test_idx].unique().tolist()
            ),
            "train_rows": int(len(temporal_split.train_idx)),
            "test_rows": int(len(temporal_split.test_idx)),
            "train_positive_rate": float(temporal_split.y_train.mean()),
            "test_positive_rate": float(temporal_split.y_test.mean()),
        },
        "models": {},
    }

    for name in MODELS:
        temporal_fit = _fit(
            _model(name),
            temporal_split.X_train,
            temporal_split.y_train,
            temporal_split.w_train,
        )
        prob = temporal_fit.predict_proba(temporal_split.X_test)[:, 1]
        w = temporal_split.w_test.to_numpy()
        y = temporal_split.y_test.to_numpy()

        random_prob = np.load(ARTIFACT_DIR / f"{name}_test_prob.npy")
        random_auc = roc_auc_score(
            random_split.y_test, random_prob, sample_weight=random_split.w_test
        )
        temporal_auc = roc_auc_score(y, prob, sample_weight=w)

        results["models"][name] = {
            "temporal_roc_auc": bootstrap_ci(y, prob, roc_auc_score, w),
            "temporal_pr_auc": bootstrap_ci(y, prob, average_precision_score, w),
            "temporal_brier": bootstrap_ci(y, prob, brier_score_loss, w),
            "random_split_roc_auc": float(random_auc),
            "auc_drop_vs_random": float(random_auc - temporal_auc),
        }

    return results


def main() -> None:
    results = evaluate_temporal()
    (ARTIFACT_DIR / "temporal_metrics.json").write_text(json.dumps(results, indent=2))

    d = results["design"]
    print(f"Train cycles: {', '.join(d['train_cycles'])}  (n={d['train_rows']})")
    print(f"Test cycle  : {', '.join(d['test_cycles'])}  (n={d['test_rows']})")
    print(
        f"Positive rate: train {d['train_positive_rate']:.4f} "
        f"-> test {d['test_positive_rate']:.4f}\n"
    )
    print(f"{'model':16s} {'temporal AUC':>22s} {'random AUC':>12s} {'drop':>8s}")
    for name, m in results["models"].items():
        ci = m["temporal_roc_auc"]
        band = f"{ci['point']:.4f} [{ci['lo']:.4f},{ci['hi']:.4f}]"
        print(
            f"{name:16s} {band:>22s} {m['random_split_roc_auc']:12.4f} "
            f"{m['auc_drop_vs_random']:+8.4f}"
        )


if __name__ == "__main__":
    main()
