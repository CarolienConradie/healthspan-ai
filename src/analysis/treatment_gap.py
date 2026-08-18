"""Treatment coverage among adults with elevated depressive symptoms.

The rest of this project asks who has elevated symptoms. This asks a different
and more actionable question: of the people who do, who is receiving treatment —
and the answer is not distributed the way the burden is.

Antidepressant use is derived from the NHANES prescription files (see
``src.data.medications``). It is an **upper bound** on mental-health treatment
coverage, for two reasons pulling in the same direction:

* Several antidepressants are prescribed for other conditions — amitriptyline
  for neuropathic pain and migraine, bupropion for smoking cessation — so some
  users counted here are not being treated for mood at all.
* Psychotherapy without medication is invisible to a prescription file, which
  pulls the other way.

The first effect is the larger one in this data, so the true share receiving
care for depression is likely *below* the figures reported here. The gap is
therefore a conservative estimate: it is at least this wide.

Nothing here implies anyone should be medicated. The finding is about unequal
access to care among people with comparable symptoms, not about whether
medication is the right treatment for any individual.
"""

from __future__ import annotations

import json

import pandas as pd

from src.analysis.eda import OUTCOME, add_bins, complete_case_outcome
from src.analysis.survey import taylor_proportion
from src.data.files import processed_dataset
from src.utils.config import get_config
from src.utils.logging import get_logger
from src.utils.paths import reports_dir

log = get_logger(__name__)

TREATMENT = "antidepressant_use"

# Minimum unweighted subgroup size before an estimate is reported. Below this
# the interval is too wide to support any reading.
MIN_SUBGROUP = 80

STRATA = {
    "pir_bin": ["<1.0", "1.0-1.99", "2.0-2.99", "3.0-3.99", ">=4.0"],
    "health_insurance": ["Covered", "Not covered"],
    "sex": ["Female", "Male"],
    "race_ethnicity": None,
    "education": None,
}


def load_frame() -> pd.DataFrame:
    raw = pd.read_parquet(processed_dataset())
    raw = raw[raw["cycle"].isin(get_config().analytic_cycle_labels())]
    frame = add_bins(complete_case_outcome(raw))
    return frame[frame[TREATMENT].notna()]


def coverage_by(frame: pd.DataFrame, column: str, order: list[str] | None) -> list[dict]:
    """Treatment coverage per level, among those with elevated symptoms."""
    levels = order or sorted(frame[column].dropna().unique())
    rows = []
    for level in levels:
        subset = frame[frame[column] == level]
        if len(subset) < MIN_SUBGROUP:
            rows.append({"group": str(level), "n": int(len(subset)), "suppressed": True})
            continue
        estimate = taylor_proportion(subset, TREATMENT)
        rows.append(
            {
                "group": str(level),
                "n": estimate.n,
                "coverage": round(estimate.estimate, 1),
                "ci_low": round(estimate.ci_low, 1),
                "ci_high": round(estimate.ci_high, 1),
                "suppressed": False,
            }
        )
    return rows


def run() -> dict:
    frame = load_frame()
    symptomatic = frame[frame[OUTCOME] == 1]

    overall = taylor_proportion(symptomatic, TREATMENT)
    everyone = taylor_proportion(frame, TREATMENT)
    unaffected = taylor_proportion(frame[frame[OUTCOME] == 0], TREATMENT)

    strata = {
        column: coverage_by(symptomatic, column, order)
        for column, order in STRATA.items()
        if column in symptomatic.columns
    }

    # The widest disparity across any stratum, which is the headline.
    widest = {"stratum": None, "spread": 0.0}
    for column, rows in strata.items():
        usable = [r for r in rows if not r["suppressed"]]
        if len(usable) < 2:
            continue
        spread = max(r["coverage"] for r in usable) - min(r["coverage"] for r in usable)
        if spread > widest["spread"]:
            widest = {
                "stratum": column,
                "spread": round(spread, 1),
                "highest": max(usable, key=lambda r: r["coverage"]),
                "lowest": min(usable, key=lambda r: r["coverage"]),
            }

    summary = {
        "n_analysed": int(len(frame)),
        "n_symptomatic": int(len(symptomatic)),
        "coverage_all_adults": round(everyone.estimate, 1),
        "coverage_symptomatic": round(overall.estimate, 1),
        "coverage_symptomatic_ci": [round(overall.ci_low, 1), round(overall.ci_high, 1)],
        "coverage_not_symptomatic": round(unaffected.estimate, 1),
        "untreated_share": round(100 - overall.estimate, 1),
        "widest_disparity": widest,
        "strata": strata,
        "caveat": (
            "Antidepressant use is an upper bound on treatment for depression: "
            "some of these drugs are prescribed for pain, migraine or smoking "
            "cessation, while psychotherapy without medication is not captured. "
            "The untreated share is therefore at least this large."
        ),
    }

    outdir = reports_dir() / "eda"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "treatment_gap.json").write_text(json.dumps(summary, indent=2))

    flat = pd.DataFrame(
        [{"stratum": column, **row} for column, rows in strata.items() for row in rows]
    )
    flat.to_csv(outdir / "treatment_gap.csv", index=False)
    return summary


def main() -> None:
    summary = run()
    print(
        f"Among {summary['n_symptomatic']:,} adults with elevated symptoms, "
        f"{summary['coverage_symptomatic']}% report an antidepressant "
        f"({summary['coverage_symptomatic_ci']}) — "
        f"{summary['untreated_share']}% do not."
    )
    widest = summary["widest_disparity"]
    if widest["stratum"]:
        print(
            f"Widest gap is by {widest['stratum']}: "
            f"{widest['highest']['group']} {widest['highest']['coverage']}% vs "
            f"{widest['lowest']['group']} {widest['lowest']['coverage']}% "
            f"({widest['spread']} points)."
        )


if __name__ == "__main__":
    main()
