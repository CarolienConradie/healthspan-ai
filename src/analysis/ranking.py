"""Rank factors by effect size, with their fragility attached.

The public conversation about depression and lifestyle is full of confident
claims — fix your sleep, walk more, cut screen time. This dataset can say
something useful about that, and what it says is uncomfortable for the framing:
the largest adjusted associations here are a clinical sleep complaint and
socioeconomic position, not the behaviours people are usually told to change.

A ranking of effect sizes alone would be its own kind of overclaiming, so every
entry carries the E-value for its confidence limit — the minimum strength an
unmeasured confounder would need to explain the association away. Two factors
with the same odds ratio are not equally believable if one would collapse under
a confounder of 1.2 and the other needs 3.5.

Categories are assigned, not derived, and the assignment is the argument: it is
what lets the page show that *structural* factors sit alongside or above the
*behavioural* ones people are told to fix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.evalue import evalue

# term -> (label, category, note). Categories:
#   structural   — position in society; largely outside individual control
#   clinical     — a diagnosis or measured condition
#   behavioural  — the things wellness advice targets
FACTORS: dict[str, tuple[str, str, str]] = {
    "C(told_trouble_sleeping)[T.Yes]": (
        "Diagnosed sleep problem",
        "clinical",
        "A doctor has told them they have trouble sleeping. Direction is "
        "unidentified: depression disrupts sleep at least as readily.",
    ),
    "C(education)[T.College graduate or above]": (
        "College degree",
        "structural",
        "Compared with less than a 9th-grade education.",
    ),
    "C(smoking_status)[T.Not at all]": (
        "Not currently smoking",
        "behavioural",
        "Compared with smoking every day.",
    ),
    "C(health_insurance)[T.Not covered]": (
        "No health insurance",
        "structural",
        "Adjusted for income and education, so this is access rather than "
        "simply poverty.",
    ),
    "pa_any_active": (
        "Any physical activity",
        "behavioural",
        "Any reported moderate or vigorous activity, versus none.",
    ),
    "condition_count": (
        "Each extra chronic condition",
        "clinical",
        "Per additional diagnosed condition.",
    ),
    "poverty_income_ratio": (
        "Each step up the income scale",
        "structural",
        "Per unit of the income-to-poverty ratio; the full range spans 0 to 5.",
    ),
    "sleep_hours": (
        "Each extra hour of sleep",
        "behavioural",
        "Linear term only. The relationship is U-shaped, so this understates "
        "what happens at the extremes.",
    ),
    "bmi": ("Each BMI point", "behavioural", "Per unit of body mass index."),
    "sedentary_minutes": (
        "Each hour sitting",
        "behavioural",
        "Rescaled from the per-minute coefficient.",
    ),
}

# Coefficients reported per unit are not comparable across variables when the
# units differ wildly. Rescale to a step a reader can picture.
RESCALE: dict[str, float] = {
    "sedentary_minutes": 60.0,  # per hour rather than per minute
}


def _effect_magnitude(odds_ratio: float) -> float:
    """Distance from the null on the log scale, so 0.5 and 2.0 rank equally."""
    return abs(np.log(odds_ratio))


def build_ranking(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rank factors across the sex-stratified adjusted models.

    ``tables`` maps sex to that sex's adjusted odds-ratio table. Effects are
    averaged across sexes on the log scale for ordering, but both are reported:
    several factors differ materially between women and men, and collapsing
    them to one number would hide the project's central finding.
    """
    rows = []
    for term, (label, category, note) in FACTORS.items():
        entry: dict = {"term": term, "label": label, "category": category, "note": note}
        magnitudes = []

        for sex, table in tables.items():
            indexed = table.set_index("term")
            if term not in indexed.index:
                continue
            record = indexed.loc[term]
            scale = RESCALE.get(term, 1.0)
            # Rescaling a per-unit odds ratio to a larger step is exponentiation
            # of the coefficient, not multiplication of the odds ratio.
            odds = float(record["or"]) ** scale
            low = float(record["ci_low"]) ** scale
            high = float(record["ci_high"]) ** scale
            robustness = evalue(odds, low, high)

            entry[sex.lower()] = {
                "or": round(odds, 3),
                "lo": round(low, 3),
                "hi": round(high, 3),
                "p": float(record["pvalue"]),
                "e_value": round(robustness.limit, 2),
                "significant": bool(record["pvalue"] < 0.05),
            }
            magnitudes.append(_effect_magnitude(odds))

        if not magnitudes:
            continue
        entry["magnitude"] = float(np.mean(magnitudes))
        entry["min_e_value"] = min(
            entry[s]["e_value"] for s in ("female", "male") if s in entry
        )
        rows.append(entry)

    ranking = pd.DataFrame(rows).sort_values("magnitude", ascending=False)
    ranking["rank"] = range(1, len(ranking) + 1)
    return ranking.reset_index(drop=True)


def category_summary(ranking: pd.DataFrame) -> dict:
    """Mean effect magnitude per category — the corrective in one number."""
    grouped = ranking.groupby("category")["magnitude"].agg(["mean", "max", "count"])
    return {
        category: {
            "mean_magnitude": round(float(row["mean"]), 4),
            "max_magnitude": round(float(row["max"]), 4),
            "n_factors": int(row["count"]),
        }
        for category, row in grouped.iterrows()
    }
