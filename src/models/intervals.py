"""Design-based uncertainty for every served prediction.

The API used to return a bare probability. Everything else in this project
carries an interval — prevalence, odds ratios, ROC-AUC, subgroup sensitivity —
except the one number a reader actually looks at, which was served to three
decimal places with nothing attached.

What the interval means
-----------------------
It is the **epistemic** uncertainty in the fitted model under the sampling
design: had NHANES drawn a different sample of PSUs from the same population,
how differently would this profile have been scored? Each Rao-Wu replicate
(``src/models/replicates.py``) is one such alternative sample; refitting on it
gives one alternative model, and the spread of their predictions for a profile
is the interval.

It is **not** a prediction interval for the individual. Two people with
identical answers can differ in outcome, and that irreducible variation is far
larger than anything here. An interval of 12-16% means "the model's estimate of
the population rate for people like this is 12-16%", not "this person's risk is
between 12% and 16%". The API says so in the response.

What is held fixed
------------------
The preprocessor — imputation medians, scaler means, one-hot categories — is
taken from the deployed fit rather than re-estimated per replicate, and the
regularisation strength C is the one already selected. Both are mild
understatements of the true uncertainty, and both buy a large amount of speed;
they are recorded in the artifact so the limitation travels with the numbers.

Each replicate refits the logistic coefficients *and* its own Platt calibration,
so calibration uncertainty is included. Only the coefficient vectors are stored
(a few hundred floats per replicate), not the models, which keeps the served
artifact at tens of kilobytes rather than tens of megabytes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.replicates import N_REPLICATES, make_replicate_weights
from src.models.splits import Split, make_split
from src.models.train import ARTIFACT_DIR, RANDOM_STATE
from src.utils.logging import get_logger

logger = get_logger(__name__)

SEXES = ("Female", "Male")
CI_LEVEL = 0.95

# A replicate whose training slice carries one outcome class cannot be fitted.
# With 2-PSU strata a replicate drops half the PSUs, so this is possible in
# principle; it is counted and reported rather than silently skipped.
MIN_POSITIVES = 10


@dataclass(frozen=True)
class ReplicateModels:
    """Coefficients for each replicate fit, plus its Platt calibration."""

    coef: np.ndarray  # (n_replicates, n_features)
    intercept: np.ndarray  # (n_replicates,)
    platt_a: np.ndarray  # (n_replicates,)
    platt_b: np.ndarray  # (n_replicates,)

    def predict_proba(self, transformed: np.ndarray) -> np.ndarray:
        """Calibrated probability per replicate for one transformed row.

        ``transformed`` is a single row of the preprocessed design matrix. The
        raw score is the logistic linear predictor; Platt scaling then maps it
        the same way the deployed calibrator does.
        """
        score = transformed @ self.coef.T + self.intercept
        return 1.0 / (1.0 + np.exp(-(self.platt_a * score + self.platt_b)))


def _platt(scores: np.ndarray, y: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    """Platt scaling: a one-feature weighted logistic of the outcome on the score."""
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(scores.reshape(-1, 1), y, sample_weight=weight)
    return float(model.coef_[0][0]), float(model.intercept_[0])


def fit_replicates(
    sex: str,
    split: Split,
    n_replicates: int = N_REPLICATES,
    random_state: int = RANDOM_STATE,
) -> tuple[ReplicateModels, dict]:
    """Refit the deployed model on each replicate sample for one sex."""
    sub = split.for_sex(sex)
    key = sex.lower()

    deployed = joblib.load(ARTIFACT_DIR / f"logistic_{key}.joblib")
    preprocessor = deployed.named_steps["pre"]
    C = deployed.named_steps["clf"].C

    X = preprocessor.transform(sub.X_train)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    y = sub.y_train.to_numpy()

    reps = make_replicate_weights(
        sub.w_train,
        sub.design_frame.loc[sub.train_idx],
        n_replicates=n_replicates,
        random_state=random_state,
    )

    coef, intercept, platt_a, platt_b = [], [], [], []
    skipped = 0
    for weights in reps.weights:
        # A replicate drops roughly half the PSUs, so check it still carries
        # enough cases to fit rather than letting sklearn raise mid-run.
        if (y[weights > 0].sum() < MIN_POSITIVES) or (len(np.unique(y[weights > 0])) < 2):
            skipped += 1
            continue
        model = LogisticRegression(C=C, max_iter=2000)
        model.fit(X, y, sample_weight=weights)
        scores = X @ model.coef_[0] + model.intercept_[0]
        a, b = _platt(scores, y, weights)

        coef.append(model.coef_[0])
        intercept.append(float(model.intercept_[0]))
        platt_a.append(a)
        platt_b.append(b)

    models = ReplicateModels(
        coef=np.asarray(coef),
        intercept=np.asarray(intercept),
        platt_a=np.asarray(platt_a),
        platt_b=np.asarray(platt_b),
    )
    meta = {
        "sex": sex,
        "n_replicates": int(models.coef.shape[0]),
        "n_requested": int(n_replicates),
        "n_skipped": skipped,
        "n_strata": reps.n_strata,
        "n_clusters": reps.n_clusters,
        "C": float(C),
        "method": "rao-wu-rescaled-bootstrap",
        "ci_level": CI_LEVEL,
        "held_fixed": ["preprocessor", "regularisation_strength_C"],
    }
    return models, meta


def interval_for(
    models: ReplicateModels,
    transformed: np.ndarray,
    point: float,
    level: float = CI_LEVEL,
) -> tuple[float, float]:
    """Rao-Wu interval around the **served** estimate for one row.

    Deliberately not a percentile interval of the replicate predictions. The
    replicates are not drawn from the deployed estimator: each fits a single
    logistic with in-sample Platt scaling, while the deployed model cross-fits
    its calibration over five folds. Those two procedures do not agree exactly,
    and the disagreement is systematic — the served probability sat at the 62nd
    percentile of its own replicate spread on average, and at the 74th for
    low-risk profiles, so a percentile interval put the point near or past its
    own upper bound.

    The Rao-Wu variance estimator is already the right construction and is what
    ``replicate_variance`` uses for every other statistic here: take the
    variance of the replicate estimates *about the full-sample estimate*, not
    about their own mean. That centres the interval on what is actually served
    and folds the procedural disagreement into the width, which makes it
    slightly conservative rather than quietly wrong.

    The arithmetic is done on the log-odds scale so the interval cannot leave
    (0, 1) and stays asymmetric where the probability is near a boundary.
    """
    probs = np.clip(models.predict_proba(transformed), 1e-9, 1 - 1e-9)
    centre = float(np.clip(point, 1e-9, 1 - 1e-9))

    eta = np.log(probs / (1 - probs))
    eta_centre = np.log(centre / (1 - centre))

    se = float(np.sqrt(np.mean((eta - eta_centre) ** 2)))
    z = 1.959963984540054 if level == 0.95 else float(_z_for(level))

    lo = eta_centre - z * se
    hi = eta_centre + z * se
    return float(1 / (1 + np.exp(-lo))), float(1 / (1 + np.exp(-hi)))


def _z_for(level: float) -> float:
    from scipy import stats

    return float(stats.norm.ppf(0.5 + level / 2.0))


def save(sex: str, models: ReplicateModels, meta: dict) -> None:
    key = sex.lower()
    np.savez_compressed(
        ARTIFACT_DIR / f"replicates_{key}.npz",
        coef=models.coef,
        intercept=models.intercept,
        platt_a=models.platt_a,
        platt_b=models.platt_b,
    )
    (ARTIFACT_DIR / f"replicates_{key}_meta.json").write_text(json.dumps(meta, indent=2))


def load(sex: str) -> tuple[ReplicateModels, dict] | None:
    """The stored replicate fits, or None when they have not been built."""
    key = sex.lower()
    path = ARTIFACT_DIR / f"replicates_{key}.npz"
    meta_path = ARTIFACT_DIR / f"replicates_{key}_meta.json"
    if not path.exists() or not meta_path.exists():
        return None
    data = np.load(path)
    models = ReplicateModels(
        coef=data["coef"],
        intercept=data["intercept"],
        platt_a=data["platt_a"],
        platt_b=data["platt_b"],
    )
    return models, json.loads(meta_path.read_text())


def _coverage_summary(sex: str, split: Split, models: ReplicateModels) -> dict:
    """How wide the intervals are, and whether they contain the served point.

    The deployed probability comes from a different estimator than the replicate
    fits (CalibratedClassifierCV with cross-fitted calibration, against a single
    Platt fit here), so the two are not guaranteed to agree. If the point
    estimate often falls outside its own interval, the interval is describing a
    different model and should not be served — so it is measured here and
    written into the artifact rather than assumed.
    """
    sub = split.for_sex(sex)
    key = sex.lower()
    deployed = joblib.load(ARTIFACT_DIR / f"logistic_{key}.joblib")
    preprocessor = deployed.named_steps["pre"]

    X = preprocessor.transform(sub.X_test)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    point = np.load(ARTIFACT_DIR / f"logistic_{key}_calibrated_test_prob.npy")

    widths, contains, offsets = [], [], []
    for row, p in zip(X, point, strict=True):
        lo, hi = interval_for(models, row, p)
        widths.append(hi - lo)
        contains.append(bool(lo <= p <= hi))
        # Where the served estimate sits inside the raw replicate spread. By
        # construction the interval now contains it, so this is the diagnostic
        # that would otherwise be hidden: 0.5 means the replicate procedure
        # agrees with the deployed one, and drift away from 0.5 is the
        # systematic disagreement the interval is absorbing.
        offsets.append(float((models.predict_proba(row) < p).mean()))

    return {
        "median_width": float(np.median(widths)),
        "mean_width": float(np.mean(widths)),
        "p90_width": float(np.quantile(widths, 0.9)),
        "point_inside_interval_rate": float(np.mean(contains)),
        "median_replicate_position_of_point": float(np.median(offsets)),
        "n_scored": int(len(widths)),
    }


def main() -> None:
    split = make_split("random")
    summary = {}
    for sex in SEXES:
        logger.info("fitting replicate models for %s", sex)
        models, meta = fit_replicates(sex, split)
        coverage = _coverage_summary(sex, split, models)
        meta["coverage"] = coverage
        save(sex, models, meta)
        summary[sex] = meta
        print(
            f"{sex}: {meta['n_replicates']} replicates "
            f"({meta['n_skipped']} skipped) over {meta['n_clusters']} PSUs; "
            f"median interval width {coverage['median_width']:.4f}; "
            f"served point inside its interval "
            f"{coverage['point_inside_interval_rate']:.1%} of the time"
        )
    (ARTIFACT_DIR / "replicates_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
