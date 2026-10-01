"""Harmonising the 2021-2023 cycle against the 2005-2020 analytic cycles.

The 2021-2023 (August 2021-August 2023) release is held as a dataset-only
reference surface because its sleep and physical-activity questionnaires were
redesigned (see ``configs/pipeline.yaml``). That decision is right for the
headline estimates. It also means the project has never tested whether its model
transports to the post-pandemic period, which is the question a reader most
wants answered.

Testing it honestly requires separating two things that a naive attempt
conflates:

1. **What the model loses** because 11 of its 36 features do not exist in
   2021-2023 — including ``told_trouble_sleeping``, its single strongest
   predictor (adjusted OR 3.46 women / 5.34 men), and every physical-activity
   item.
2. **What changes in the population** between the periods.

A model refitted on the surviving features is a *different, weaker* model. Run
against 2021-2023 alone, any drop it shows is both effects at once, and
reporting that as "performance degrades after the pandemic" would be wrong.

This module defines only the harmonisation. The experiment that uses it
(``src/models/transport.py``) evaluates the reduced model on *both* the
2017-2020 holdout and 2021-2023, so the two effects can be reported separately.

What is crosswalked, and what is not
------------------------------------
``marital_status`` — safe. NCHS released only the 3-category disclosure recode
DMDMARTZ from 2017 onward. Collapsing the earlier 6-category coding into those
same 3 categories loses granularity but invents nothing, and both sides then
mean the same thing.

``sleep_hours`` — **not safe, and offered separately**. SLD010H asked usual
hours of sleep directly; the redesigned SLD012 derives it from reported bed and
wake times (adapted from the Munich ChronoType Questionnaire). They are
different instruments for a similar construct, and they disagree: 7.10 hours
mean against 7.61, a shift of about half an hour that is at least partly the
instrument rather than the population. Treating them as one column would bake
that shift into a drift estimate and read it as a change in how Americans sleep.

So the sleep crosswalk is opt-in, the transport experiment reports results with
and without it, and the gap between the two is the stated price of the
assumption.

Nothing else is recoverable. ``told_trouble_sleeping``, the four snoring and
sleepiness items, all physical activity, emphysema, chronic bronchitis and gout
have no 2021-2023 counterpart at all; no crosswalk can conjure them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The 3-category scheme NCHS itself uses from 2017 onward (DMDMARTZ).
MARITAL_COLLAPSE = {
    "Married": "Married or living with partner",
    "Living with partner": "Married or living with partner",
    "Widowed": "Widowed, divorced or separated",
    "Divorced": "Widowed, divorced or separated",
    "Separated": "Widowed, divorced or separated",
    "Never married": "Never married",
}

# Features with no 2021-2023 counterpart. Listed explicitly rather than derived
# from a missingness scan, so that a future cycle that happens to be all-null
# for an unrelated reason does not silently join this set.
UNAVAILABLE_2021_2023 = (
    "told_trouble_sleeping",
    "snoring_frequency",
    "snort_stop_breathing_frequency",
    "daytime_sleepiness",
    "pa_total_met_min",
    "pa_any_active",
    "condition_emphysema",
    "condition_chronic_bronchitis",
    "condition_gout",
)

# Recoverable only under the instrument assumption described above.
SLEEP_CROSSWALK_COLUMN = "sleep_hours_2021_2023"
MARITAL_CROSSWALK_COLUMN = "marital_status_2021_2023"


def harmonise_marital_status(frame: pd.DataFrame) -> pd.Series:
    """One marital-status column meaning the same thing in every cycle.

    Rows from 2021-2023 already carry the 3-category recode; earlier rows carry
    the 6-category coding and are collapsed into it. A value outside the known
    set becomes NA rather than passing through, so an unmapped category cannot
    silently become its own level in a model.
    """
    collapsed = frame["marital_status"].map(MARITAL_COLLAPSE)
    if MARITAL_CROSSWALK_COLUMN in frame.columns:
        collapsed = collapsed.fillna(frame[MARITAL_CROSSWALK_COLUMN])
    # np.nan rather than pd.NA: scikit-learn's SimpleImputer detects missing
    # object values with `X != X`, which pd.NA answers with a TypeError and
    # None answers with False — so either one silently breaks the pipeline.
    return collapsed.astype("object").where(
        collapsed.isin(set(MARITAL_COLLAPSE.values())), other=np.nan
    )


def harmonise_sleep_hours(frame: pd.DataFrame) -> pd.Series:
    """One sleep-hours column, under the instrument assumption.

    Only call this when the caller intends to accept that SLD010H and SLD012
    measure the same thing. ``sleep_instrument_shift`` quantifies what is being
    assumed away.
    """
    hours = frame["sleep_hours"]
    if SLEEP_CROSSWALK_COLUMN in frame.columns:
        hours = hours.fillna(frame[SLEEP_CROSSWALK_COLUMN])
    return hours


def sleep_instrument_shift(frame: pd.DataFrame, cycle_col: str = "cycle") -> dict:
    """Mean sleep hours either side of the questionnaire redesign.

    Reported with any result that uses the sleep crosswalk, because the size of
    this gap is the size of the assumption.
    """
    later = frame[frame[cycle_col] == "2021-2023"]
    earlier = frame[~frame[cycle_col].isin(["2021-2023", "2017-2018"])]
    old = float(earlier["sleep_hours"].mean())
    new = (
        float(later[SLEEP_CROSSWALK_COLUMN].mean())
        if SLEEP_CROSSWALK_COLUMN in later.columns
        else float("nan")
    )
    return {
        "instrument_2005_2020": "SLD010H (usual hours, asked directly)",
        "instrument_2021_2023": "SLD012 (derived from bed/wake times)",
        "mean_hours_2005_2020": round(old, 3),
        "mean_hours_2021_2023": round(new, 3),
        "shift_hours": round(new - old, 3),
    }


def transportable_features(
    columns: list[str], include_sleep: bool
) -> list[str]:
    """The subset of engineered features that exists in 2021-2023.

    ``columns`` is the full engineered feature list; everything with no
    counterpart is dropped, and ``sleep_hours`` is kept only when the caller has
    opted into the instrument assumption.
    """
    dropped = set(UNAVAILABLE_2021_2023)
    if not include_sleep:
        dropped.add("sleep_hours")
    return [c for c in columns if c not in dropped]
