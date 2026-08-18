"""Antidepressant use, derived from the NHANES prescription files.

The prescription file (RXQ_RX) is one row per medication, not per person, so it
cannot be merged onto the analytic frame directly — it has to be classified and
then collapsed to a person-level indicator.

Drugs are classified using the Multum therapeutic categories published in the
cross-cycle drug file (RXQ_DRUG), matched on drug ID. Matching on the category
rather than on drug names avoids maintaining a hand-written list that silently
misses newer agents, and it captures the "unspecified" entries NHANES uses when
a respondent could not name the drug precisely.

What this indicator means, and does not
---------------------------------------
It records that a respondent reported taking a prescription antidepressant in
the past 30 days. It does not mean they have depression: several of these drugs
are prescribed for neuropathic pain, migraine, insomnia and smoking cessation.
Amitriptyline in particular is widely used at low doses for pain, and bupropion
is prescribed for smoking cessation. Treated as "receiving treatment for
depression" it would overcount, which is why the analysis reports it as
*antidepressant use* and treats the treatment-gap figure as an upper bound on
coverage — the true share of symptomatic people receiving mental-health care is
lower, not higher.
"""

from __future__ import annotations

import pandas as pd

from src.utils.config import Cycle
from src.utils.logging import get_logger
from src.utils.paths import external_dir, raw_dir

log = get_logger(__name__)

DRUG_FILE = "RXQ_DRUG.XPT"
PRESCRIPTION_STEM = "RXQ_RX"

# Multum category names are published as text alongside their codes. Matching on
# the name keeps the rule readable and survives code renumbering between cycles.
ANTIDEPRESSANT_LABEL = "ANTIDEPRESSANT"

# RXDUSE: 1 = took prescription medication in the past 30 days.
TOOK_MEDICATION = 1.0


def drug_classification_path():
    return external_dir() / DRUG_FILE


def antidepressant_drug_ids() -> set[str]:
    """Drug IDs whose Multum categories include an antidepressant class."""
    path = drug_classification_path()
    if not path.exists():
        log.warning("Drug classification file missing at %s", path)
        return set()

    drugs = pd.read_sas(path, encoding="latin-1")
    name_columns = [c for c in drugs.columns if c.startswith("RXDDCN")]
    labels = drugs[name_columns].fillna("").agg(" | ".join, axis=1).str.upper()
    matched = drugs.loc[labels.str.contains(ANTIDEPRESSANT_LABEL), "RXDDRGID"]
    return {str(v).strip() for v in matched.dropna()}


def person_level_use(cycle: Cycle) -> pd.DataFrame:
    """One row per respondent: whether they reported an antidepressant.

    Respondents present in the prescription file who take no antidepressant get
    0; respondents absent from the file entirely are left out, so the merge
    yields NaN for them rather than a false 0. Being absent means the question
    was not answered, which is not the same as answering "no".
    """
    path = raw_dir() / cycle.label / f"{cycle.file_name(PRESCRIPTION_STEM)}.XPT"
    if not path.exists():
        log.warning("Prescription file missing for %s", cycle.label)
        return pd.DataFrame(columns=["SEQN", "antidepressant_use", "n_prescriptions"])

    frame = pd.read_sas(path, encoding="latin-1")

    # The 2021-2023 prescription file omits the drug identifier, so its
    # medications cannot be classified. That cycle is dataset-only and never
    # enters an estimate, but the absence is reported rather than silently
    # yielding a frame of zeros that would look like "nobody takes these".
    if "RXDDRGID" not in frame.columns:
        log.warning(
            "%s prescription file has no RXDDRGID column; antidepressant use "
            "cannot be derived for this cycle",
            cycle.label,
        )
        return pd.DataFrame(columns=["SEQN", "antidepressant_use", "n_prescriptions"])

    frame["RXDDRGID"] = frame["RXDDRGID"].astype(str).str.strip()

    ids = antidepressant_drug_ids()
    frame["_is_antidepressant"] = frame["RXDDRGID"].isin(ids)

    # A respondent reporting no medication use appears once with RXDUSE == 2 and
    # a blank drug ID; that is a genuine zero, not a missing value.
    grouped = frame.groupby("SEQN", observed=True).agg(
        antidepressant_use=("_is_antidepressant", "max"),
        n_prescriptions=(
            "RXDUSE",
            lambda s: int((s == TOOK_MEDICATION).sum()),
        ),
    )
    grouped["antidepressant_use"] = grouped["antidepressant_use"].astype(float)
    return grouped.reset_index()


def build(cycles: list[Cycle]) -> pd.DataFrame:
    """Person-level antidepressant use across cycles."""
    frames = []
    for cycle in cycles:
        frame = person_level_use(cycle)
        if not frame.empty:
            frame["cycle"] = cycle.label
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["SEQN", "antidepressant_use", "n_prescriptions", "cycle"])
    return pd.concat(frames, ignore_index=True)
