"""Fit weighted logistic models and write results to reports/eda/.

Usage: python -m src.analysis.run_stats
Produces:
  - reports/eda/univariate_ors.csv   one weighted logit per predictor
  - reports/eda/adjusted_model.csv   multivariable ORs
  - reports/eda/interactions.csv     targeted interaction tests
"""

from __future__ import annotations

import pandas as pd

from src.analysis.eda import add_bins, complete_case_outcome
from src.analysis.evalue import evalue_table
from src.analysis.stats import adjusted_model, run_interactions, univariate_tables
from src.data.files import processed_dataset
from src.utils.config import get_config
from src.utils.logging import get_logger
from src.utils.paths import reports_dir

log = get_logger(__name__)

UNIVARIATE_PREDICTORS = [
    "sex",
    "age_years",
    "race_ethnicity",
    "education",
    "marital_status",
    "poverty_income_ratio",
    "sleep_hours",
    "snoring_frequency",
    "told_trouble_sleeping",
    "daytime_sleepiness",
    "pa_any_active",
    "sedentary_minutes",
    "smoking_status",
    "drinking_frequency",
    "bmi",
    "diabetes_status",
    "condition_count",
    "health_insurance",
    "labor_force_status",
]


def main() -> None:
    cfg = get_config()
    raw = pd.read_parquet(processed_dataset())
    # Dataset-only cycles (2021-2023) are excluded: redesigned sleep/activity
    # questionnaires make their features non-comparable with 2005-2020.
    raw = raw[raw["cycle"].isin(cfg.analytic_cycle_labels())]
    df = add_bins(complete_case_outcome(raw))
    condition_cols = [c for c in df.columns if c.startswith("condition_")]
    df["condition_count"] = df[condition_cols].sum(axis=1)

    outdir = reports_dir() / "eda"
    outdir.mkdir(parents=True, exist_ok=True)

    univ = univariate_tables(df, UNIVARIATE_PREDICTORS)
    univ_long = pd.concat(
        {k: v.reset_index() for k, v in univ.items()}, names=["predictor", "term"]
    ).reset_index(level=0)
    univ_long = univ_long.rename(columns={"index": "term"})
    univ_long.to_csv(outdir / "univariate_ors.csv", index=False)

    univ_by_sex = pd.concat(
        [
            pd.concat(
                {k: v.reset_index() for k, v in univariate_tables(
                    df[df["sex"] == sex],
                    [p for p in UNIVARIATE_PREDICTORS if p != "sex"],
                ).items()},
                names=["predictor", "term"],
            ).reset_index(level=0).assign(sex=sex)
            for sex in ["Female", "Male"]
        ]
    ).rename(columns={"index": "term"})
    univ_by_sex.to_csv(outdir / "univariate_ors_by_sex.csv", index=False)

    adjusted, adjusted_tab = adjusted_model(df)
    adjusted_tab.reset_index().rename(columns={"index": "term"}).to_csv(
        outdir / "adjusted_model.csv", index=False
    )

    interactions = run_interactions(df)
    interactions.to_csv(outdir / "interactions.csv", index=False)

    sex_models = {}
    evalues = []
    for sex in ["Female", "Male"]:
        result, tab = adjusted_model(df[df["sex"] == sex], include_sex=False)
        flat = tab.reset_index().rename(columns={"index": "term"})
        flat.to_csv(outdir / f"adjusted_model_{sex.lower()}.csv", index=False)
        sex_models[sex] = {"n": int((df["sex"] == sex).sum()), "aic": float(result.aic)}

        # How strong would unmeasured confounding have to be to explain each
        # association away? Reported for every adjusted term so the fragile
        # findings are as visible as the robust ones.
        sex_evalues = evalue_table(flat)
        sex_evalues.insert(0, "sex", sex)
        evalues.append(sex_evalues)

    pd.concat(evalues, ignore_index=True).to_csv(
        outdir / "evalues_by_sex.csv", index=False
    )

    pd.DataFrame.from_dict(sex_models, orient="index").to_csv(
        outdir / "adjusted_model_by_sex_summary.csv"
    )

    log.info("Wrote univariate (%s predictors), adjusted, and interaction results to %s",
             len(univ), outdir)
    log.info("Adjusted model: %s params, AIC=%.1f", len(adjusted_tab), adjusted.aic)
    log.info("Sex-stratified adjusted models: %s", sex_models)


if __name__ == "__main__":
    main()
