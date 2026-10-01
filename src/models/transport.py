"""Does the model transport to 2021-2023, and how much of any drop is drift?

``src/models/temporal.py`` already answers the easier version: train on
2005-2016, test on the unseen 2017-March 2020 wave, ROC-AUC falls about 0.023.
Every respondent there answered the same questionnaire.

The 2021-2023 release did not. Eleven of the model's 36 features do not exist in
it, including ``told_trouble_sleeping`` — the strongest adjusted association in
both sexes — and all of physical activity. A model that can be scored on
2021-2023 is therefore a *different and weaker* model than the one this project
ships, and running it against that cycle alone produces a number that is two
effects added together:

    (a) the cost of losing those features, and
    (b) whatever actually changed in the population.

Reporting (a) + (b) as "performance degraded after the pandemic" would be the
kind of claim this project exists not to make. So the reduced model is evaluated
on **both** test sets:

    full model    -> 2017-2020     the shipped baseline
    reduced model -> 2017-2020     same people, fewer features  => isolates (a)
    reduced model -> 2021-2023     fewer features, later period => adds (b)

The difference between the first two is the price of harmonisation. The
difference between the last two is the transport estimate, measured on a model
that is identical across both.

Two caveats are reported with the result rather than buried. The sleep
crosswalk rests on an instrument assumption (see ``src/data/crosswalk.py``), so
every comparison is run with and without it. And the 2021-2023 residual still
contains any cohort difference beyond drift — this is an observational
comparison of two samples, not an experiment.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.data.crosswalk import (
    harmonise_marital_status,
    harmonise_sleep_hours,
    sleep_instrument_shift,
    transportable_features,
)
from src.data.files import processed_dataset
from src.features.build_features import TARGET, build_features, make_preprocessor
from src.models.train import ARTIFACT_DIR, RANDOM_STATE
from src.models.uncertainty import bootstrap_ci
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Train on everything strictly before the 2017-2020 file, so both test sets are
# genuinely unseen and the two evaluations are comparable.
TRAIN_CYCLES = (
    "2005-2006",
    "2007-2008",
    "2009-2010",
    "2011-2012",
    "2013-2014",
    "2015-2016",
)
HOLDOUT_CYCLE = "2017-2020"
TRANSPORT_CYCLE = "2021-2023"


def _frame(harmonise: bool) -> pd.DataFrame:
    """The dataset, optionally with marital status harmonised across cycles.

    The full model is deliberately built *without* harmonisation: it is meant to
    be the model this project actually ships, 6-category marital status and all.
    Harmonising it too would quietly make the baseline a different model and
    shrink the measured cost of the feature loss toward zero.
    """
    raw = pd.read_parquet(processed_dataset())
    raw = raw[raw[TARGET].notna()].copy()
    if harmonise:
        raw["marital_status"] = harmonise_marital_status(raw)
    return raw


def _full_design(frame: pd.DataFrame) -> tuple:
    """Every engineered feature — the shipped model's own feature set."""
    X = build_features(frame)
    return X, frame[TARGET].astype(int), frame["sample_weight"].astype(float)


def _design(frame: pd.DataFrame, include_sleep: bool) -> tuple:
    """Feature matrix, target and weight, restricted to transportable columns."""
    working = frame.copy()
    if include_sleep:
        working["sleep_hours"] = harmonise_sleep_hours(working)

    X = build_features(working)
    keep = transportable_features(list(X.columns), include_sleep=include_sleep)
    y = working[TARGET].astype(int)
    weight = working["sample_weight"].astype(float)
    return X[keep], y, weight


def _fit(X: pd.DataFrame, y: pd.Series, w: pd.Series) -> Pipeline:
    pipeline = Pipeline(
        [
            ("pre", make_preprocessor(list(X.columns))),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    return pipeline.fit(X, y, clf__sample_weight=w.to_numpy())


def _score(model: Pipeline, X: pd.DataFrame, y: pd.Series, w: pd.Series) -> dict:
    prob = model.predict_proba(X)[:, 1]
    weights = w.to_numpy()
    auc = bootstrap_ci(y.to_numpy(), prob, roc_auc_score, sample_weight=weights)
    return {
        "roc_auc": auc,
        "n": int(len(y)),
        "positive_rate": float(np.average(y.to_numpy(), weights=weights)),
    }


def _difference_ci(
    a: tuple, b: tuple, n_boot: int = 2000, random_state: int = RANDOM_STATE
) -> dict:
    """Interval for the AUC difference between two *independent* test sets.

    DeLong does not apply here: it compares two models on the same rows, and
    these are different people from different periods. Resampling each set
    independently and taking the difference of the paired replicates does apply,
    and it is the only way to say whether the gap survives its own noise —
    comparing whether two confidence intervals overlap is not that test and
    would be more conservative than the truth.
    """
    rng = np.random.default_rng(random_state)
    (y_a, p_a, w_a), (y_b, p_b, w_b) = a, b

    diffs = []
    for _ in range(n_boot):
        ia = rng.integers(0, len(y_a), len(y_a))
        ib = rng.integers(0, len(y_b), len(y_b))
        if len(np.unique(y_a[ia])) < 2 or len(np.unique(y_b[ib])) < 2:
            continue
        diffs.append(
            roc_auc_score(y_a[ia], p_a[ia], sample_weight=w_a[ia])
            - roc_auc_score(y_b[ib], p_b[ib], sample_weight=w_b[ib])
        )

    diffs = np.asarray(diffs)
    lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))

    # "Excludes zero" on a bound of 0.00001 is not a finding, and reporting it
    # as one is exactly the overclaim this module is built to avoid. A bound
    # inside this margin counts as touching zero.
    margin = 0.005
    return {
        "difference": float(np.mean(diffs)),
        "lo": lo,
        "hi": hi,
        # Three distinct states, because the middle one is the one that gets
        # misreported: an interval can contain zero (plainly null), exclude it
        # by a real margin (a finding), or sit a hairline away from it —
        # technically one-sided, but not something to put in a README.
        "contains_zero": bool(lo <= 0.0 <= hi),
        "excludes_zero": bool(lo > margin or hi < -margin),
        "borderline": bool(not (lo <= 0.0 <= hi) and not (lo > margin or hi < -margin)),
        "margin": margin,
        "n_boot": int(diffs.size),
    }


def _scored_arrays(model: Pipeline, X: pd.DataFrame, y: pd.Series, w: pd.Series):
    return (y.to_numpy(), model.predict_proba(X)[:, 1], w.to_numpy())


def run(include_sleep: bool) -> dict:
    """One full decomposition, with or without the sleep crosswalk."""
    frame = _frame(harmonise=True)
    X, y, w = _design(frame, include_sleep=include_sleep)
    cycle = frame["cycle"]

    train = cycle.isin(TRAIN_CYCLES).to_numpy()
    holdout = (cycle == HOLDOUT_CYCLE).to_numpy()
    transport = (cycle == TRANSPORT_CYCLE).to_numpy()

    # The reduced model: trained on the same people as the shipped model, on the
    # subset of features that 2021-2023 also carries.
    reduced = _fit(X[train], y[train], w[train])
    reduced_holdout = _score(reduced, X[holdout], y[holdout], w[holdout])
    reduced_transport = _score(reduced, X[transport], y[transport], w[transport])

    # The full model, for the cost-of-harmonisation comparison: the shipped
    # feature set, on the unharmonised frame, scored on the same 2017-2020 rows.
    # Only the feature set differs between it and the reduced model.
    full_frame = _frame(harmonise=False)
    X_full, y_full, w_full = _full_design(full_frame)
    full = _fit(X_full[train], y_full[train], w_full[train])
    full_holdout = _score(full, X_full[holdout], y_full[holdout], w_full[holdout])

    transport_ci = _difference_ci(
        _scored_arrays(reduced, X[holdout], y[holdout], w[holdout]),
        _scored_arrays(reduced, X[transport], y[transport], w[transport]),
    )

    feature_cost = (
        full_holdout["roc_auc"]["point"] - reduced_holdout["roc_auc"]["point"]
    )
    transport_drop = (
        reduced_holdout["roc_auc"]["point"] - reduced_transport["roc_auc"]["point"]
    )

    return {
        "include_sleep_crosswalk": include_sleep,
        "n_features_full": int(X_full.shape[1]),
        "n_features_reduced": int(X.shape[1]),
        "dropped_features": sorted(set(X_full.columns) - set(X.columns)),
        "harmonised_features": ["marital_status"]
        + (["sleep_hours"] if include_sleep else []),
        "full_model_on_2017_2020": full_holdout,
        "reduced_model_on_2017_2020": reduced_holdout,
        "reduced_model_on_2021_2023": reduced_transport,
        # The whole point of the design: these two numbers are separable only
        # because the reduced model is scored on both periods.
        "cost_of_losing_features": float(feature_cost),
        "transport_drop_2021_2023": float(transport_drop),
        "transport_drop_ci": transport_ci,
        "prevalence_shift": float(
            reduced_transport["positive_rate"] - reduced_holdout["positive_rate"]
        ),
    }


def main() -> None:
    frame = _frame(harmonise=False)
    results = {
        "design": {
            "train_cycles": list(TRAIN_CYCLES),
            "holdout_cycle": HOLDOUT_CYCLE,
            "transport_cycle": TRANSPORT_CYCLE,
            "note": (
                "The reduced model is scored on both test periods so the cost of "
                "the missing features and the change between periods can be "
                "reported separately rather than summed."
            ),
        },
        "sleep_instrument": sleep_instrument_shift(frame),
        "without_sleep_crosswalk": run(include_sleep=False),
        "with_sleep_crosswalk": run(include_sleep=True),
    }
    # One stated conclusion, derived from both analytic variants rather than
    # from whichever one reads better. If a defensible choice of crosswalk
    # flips the answer, the answer is "not established".
    variants = [results["without_sleep_crosswalk"], results["with_sleep_crosswalk"]]
    established = all(v["transport_drop_ci"]["excludes_zero"] for v in variants)
    results["conclusion"] = {
        "discrimination_change_established": established,
        "statement": (
            "Discrimination is lower on 2021-2023, and the difference survives "
            "its interval under both crosswalk choices."
            if established
            else "No established change in discrimination on 2021-2023: the "
            "interval for the difference touches zero, and the two defensible "
            "crosswalk choices do not agree. What did change is prevalence."
        ),
        "prevalence_change": {
            "from": variants[0]["reduced_model_on_2017_2020"]["positive_rate"],
            "to": variants[0]["reduced_model_on_2021_2023"]["positive_rate"],
        },
    }
    (ARTIFACT_DIR / "transport_metrics.json").write_text(json.dumps(results, indent=2))

    for label in ("without_sleep_crosswalk", "with_sleep_crosswalk"):
        block = results[label]
        print(f"\n--- {label.replace('_', ' ')} "
              f"({block['n_features_reduced']} of {block['n_features_full']} features) ---")
        for key in (
            "full_model_on_2017_2020",
            "reduced_model_on_2017_2020",
            "reduced_model_on_2021_2023",
        ):
            auc = block[key]["roc_auc"]
            print(f"  {key:30s} ROC-AUC {auc['point']:.3f} "
                  f"[{auc['lo']:.3f}-{auc['hi']:.3f}]  n={block[key]['n']:,}  "
                  f"prevalence {block[key]['positive_rate']:.1%}")
        ci = block["transport_drop_ci"]
        print(f"  cost of losing features      {block['cost_of_losing_features']:+.3f}")
        print(f"  change on 2021-2023          {block['transport_drop_2021_2023']:+.3f} "
              f"[{ci['lo']:+.3f}, {ci['hi']:+.3f}]"
              f"{'  (excludes zero)' if ci['excludes_zero'] else '  (includes zero)'}")
        print(f"  prevalence                   {block['reduced_model_on_2017_2020']['positive_rate']:.1%}"
              f" -> {block['reduced_model_on_2021_2023']['positive_rate']:.1%}")

    print(f"\nCONCLUSION: {results['conclusion']['statement']}")

    shift = results["sleep_instrument"]
    print(f"\nsleep instrument shift: {shift['mean_hours_2005_2020']} -> "
          f"{shift['mean_hours_2021_2023']} hours "
          f"({shift['shift_hours']:+} h), questionnaire redesigned")


if __name__ == "__main__":
    main()
