"""Canonical train/test splits shared by every model in the project.

Why this module exists
----------------------
Each model used to draw its own ``train_test_split``. The pooled models split
the full analytic frame; the sex-specific models split each sex subset
independently. Both splits were honest *in isolation* — no model ever saw its
own test rows during fitting — but they were not the same split, so their
metrics were not comparable. In the original artifacts, 79.7% of the rows in
the female-specific test set were in the pooled *training* set, which made the
published "pooled ROC-AUC 0.80 vs women 0.81 / men 0.79" comparison meaningless.

Here a single split is drawn once over the analytic frame and every downstream
model derives its rows from it. The sex-specific test set is then exactly the
female (or male) slice of the shared test set, so pooled and stratified models
are scored on the same people and the comparison is like-for-like.

Two split strategies are provided:

``random``
    Stratified 80/20 on the outcome. The default, and what the headline
    metrics use.

``temporal``
    Train on the earlier cycles, test on the most recent. A stricter and more
    honest test of whether the model transports to a future survey wave, since
    a random split lets rows from the same cycle appear on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.files import processed_dataset
from src.features.build_features import TARGET, build_features
from src.utils.config import get_config

RANDOM_STATE = 42
TEST_SIZE = 0.2

# NHANES design columns: the variance stratum and the masked PSU within it.
DESIGN_COLUMNS = ["survey_strata", "survey_psu"]

# Cycles held out by the temporal split. 2017-2020 is the most recent analytic
# cycle (the pre-pandemic file); everything earlier is training data.
TEMPORAL_TEST_CYCLES = ("2017-2020",)


@dataclass(frozen=True)
class Split:
    """A fitted split over the analytic frame.

    ``X``/``y`` are the full analytic feature matrix and target; ``train_idx``
    and ``test_idx`` index into them. Holding indices rather than frames lets
    callers derive subsets (for example one sex) without re-splitting.
    """

    X: pd.DataFrame
    y: pd.Series
    train_idx: pd.Index
    test_idx: pd.Index
    strategy: str
    cycle: pd.Series
    weight: pd.Series
    # Stratum and PSU per row. These are deliberately excluded from the feature
    # matrix, but they are part of how the sample was drawn, so anything that
    # wants design-based variance (see src/models/replicates.py) needs them and
    # cannot recover them from X. Optional so a synthetic Split can omit them;
    # ``design_frame`` raises a usable error rather than a KeyError when it does.
    design: pd.DataFrame | None = None

    @property
    def design_frame(self) -> pd.DataFrame:
        if self.design is None:
            raise ValueError(
                "This Split carries no survey design columns, so design-based "
                "variance cannot be computed from it. Build it with make_split()."
            )
        return self.design

    @property
    def X_train(self) -> pd.DataFrame:
        return self.X.loc[self.train_idx]

    @property
    def X_test(self) -> pd.DataFrame:
        return self.X.loc[self.test_idx]

    @property
    def y_train(self) -> pd.Series:
        return self.y.loc[self.train_idx]

    @property
    def y_test(self) -> pd.Series:
        return self.y.loc[self.test_idx]

    @property
    def w_train(self) -> pd.Series:
        return self.weight.loc[self.train_idx]

    @property
    def w_test(self) -> pd.Series:
        return self.weight.loc[self.test_idx]

    def for_sex(self, sex: str) -> Split:
        """Restrict the split to one sex, preserving the shared partition.

        The returned test set is exactly the ``sex`` slice of the shared test
        set, which is what makes sex-specific metrics comparable with pooled
        ones.
        """
        mask = self.X["sex"] == sex
        rows = self.X.index[mask]
        return Split(
            X=self.X.loc[rows],
            y=self.y.loc[rows],
            train_idx=self.train_idx.intersection(rows),
            test_idx=self.test_idx.intersection(rows),
            strategy=self.strategy,
            cycle=self.cycle.loc[rows],
            weight=self.weight.loc[rows],
            design=None if self.design is None else self.design.loc[rows],
        )

    def summary(self) -> dict:
        return {
            "strategy": self.strategy,
            "train_rows": int(len(self.train_idx)),
            "test_rows": int(len(self.test_idx)),
            "features": int(self.X.shape[1]),
            "train_positive_rate": float(self.y_train.mean()),
            "test_positive_rate": float(self.y_test.mean()),
        }


def load_analytic_frame() -> tuple[
    pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.DataFrame
]:
    """Features, target, cycle and survey weight for complete-case outcomes.

    The survey weight is the pooled MEC weight (already scaled by each cycle's
    time share in the cleaning step). NHANES oversamples several subgroups, so
    an unweighted fit silently targets the sample rather than the population;
    carrying the weight here lets the training code pass it as ``sample_weight``
    and lets evaluation report weighted metrics.
    """
    raw = pd.read_parquet(processed_dataset())
    raw = raw[raw["cycle"].isin(get_config().analytic_cycle_labels())]
    complete = raw[raw[TARGET].notna()].copy()
    X = build_features(complete)
    y = complete[TARGET].astype(int)
    weight = complete["sample_weight"].astype(float)
    # A non-positive or missing weight cannot contribute to a weighted estimate.
    weight = weight.where(weight.gt(0), other=float("nan"))
    design = complete[DESIGN_COLUMNS].copy()
    return X, y, complete["cycle"], weight, design


VALID_STRATEGIES = ("random", "temporal")


def make_split(strategy: str = "random") -> Split:
    """Draw the canonical split. Deterministic for a given strategy.

    The strategy is validated before the dataset is read: loading the analytic
    frame is expensive, and failing afterwards on a typo wastes that work and
    reports a confusing FileNotFoundError instead of the real mistake.
    """
    if strategy not in VALID_STRATEGIES:
        raise ValueError(
            f"Unknown split strategy: {strategy!r}. Expected one of {VALID_STRATEGIES}."
        )

    X, y, cycle, weight, design = load_analytic_frame()

    if strategy == "random":
        train_idx, test_idx = train_test_split(
            X.index, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
    else:
        held_out = cycle.isin(TEMPORAL_TEST_CYCLES)
        train_idx, test_idx = X.index[~held_out], X.index[held_out]

    return Split(
        X=X,
        y=y,
        train_idx=pd.Index(train_idx),
        test_idx=pd.Index(test_idx),
        strategy=strategy,
        cycle=cycle,
        weight=weight,
        design=design,
    )
