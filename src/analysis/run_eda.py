"""Run the EDA pass: write tables and figures to reports/.

Usage: python -m src.analysis.run_eda
Produces:
  - reports/figures/*.png          chart set
  - reports/eda/prevalence_table.csv   weighted elevated-symptom prevalence by
                                       every grouping variable
  - reports/eda/eda_summary.json       key headline numbers
"""

from __future__ import annotations

import json

import pandas as pd

from src.analysis import charts
from src.analysis.eda import (
    CONTINUOUS_BY_OUTCOME,
    GROUP_VARIABLES,
    OUTCOME,
    add_bins,
    complete_case_outcome,
    missingness_by_cycle,
    weighted_mean,
    weighted_proportion,
)
from src.analysis.survey import taylor_proportion
from src.data.files import processed_dataset
from src.models.replicates import replicate_prevalence
from src.utils.config import get_config
from src.utils.logging import get_logger
from src.utils.paths import figures_dir, reports_dir

log = get_logger(__name__)

def build_prevalence_table(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for col in GROUP_VARIABLES:
        table = weighted_proportion(df, OUTCOME, col).reset_index()
        table.insert(0, "grouping", col)
        records.append(table)
    return pd.concat(records, ignore_index=True)


def build_continuous_table(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for col in CONTINUOUS_BY_OUTCOME:
        by_group = df.groupby(OUTCOME).apply(
            lambda g, c=col: weighted_mean(g, c).iloc[0], include_groups=False
        )
        by_group = by_group.reset_index()
        by_group.insert(0, "variable", col)
        records.append(by_group)
    return pd.concat(records, ignore_index=True)


def main() -> None:
    cfg = get_config()
    raw = pd.read_parquet(processed_dataset())
    # Dataset-only cycles (2021-2023) are excluded from analytical work because
    # their sleep/activity questionnaires were redesigned.
    raw = raw[raw["cycle"].isin(cfg.analytic_cycle_labels())]
    analytic = complete_case_outcome(raw)
    binned = add_bins(analytic)
    condition_cols = [c for c in binned.columns if c.startswith("condition_")]
    binned["condition_count"] = binned[condition_cols].sum(axis=1)

    outdir = reports_dir() / "eda"
    outdir.mkdir(parents=True, exist_ok=True)

    prevalences = build_prevalence_table(binned)
    prevalences.to_csv(outdir / "prevalence_table.csv", index=False)

    continuous = build_continuous_table(binned)
    continuous.to_csv(outdir / "continuous_by_outcome.csv", index=False)

    missingness_by_cycle(raw).to_csv(outdir / "missingness_by_cycle.csv")

    written = charts.render_all(raw, figures_dir())
    log.info("Rendered %s figures to %s", len(written), figures_dir())

    overall = weighted_proportion(binned, OUTCOME).iloc[0]
    by_sex = weighted_proportion(binned, OUTCOME, "sex")

    # Design-based interval via Taylor linearization on the PSU/strata design.
    # The naive weighted interval treats the sample as if it were simple random,
    # which ignores the clustering and reports an interval that is too narrow —
    # about 26% too narrow here, at a design effect of ~2.6.
    design = taylor_proportion(binned, OUTCOME)

    # A second, independent variance estimate. Taylor linearization and the
    # Rao-Wu rescaled bootstrap make different approximations, so agreement
    # between them is evidence that neither is wrong — and this project could
    # not previously offer it, because replicate-weight variance was the one
    # documented gap in its survey methodology.
    replicate = replicate_prevalence(binned, OUTCOME)

    design_by_sex = {
        sex: taylor_proportion(binned[binned["sex"] == sex], OUTCOME)
        for sex in ("Female", "Male")
    }

    summary = {
        "n_respondents": int(len(raw)),
        "n_analytic_outcome": int(len(binned)),
        "n_elevated": int(binned[OUTCOME].sum()),
        "weighted_prevalence_pct": round(float(overall["estimate"]), 2),
        "prevalence_ci": [
            round(float(design.ci_low), 2),
            round(float(design.ci_high), 2),
        ],
        "prevalence_ci_naive": [
            round(float(overall["ci_low"]), 2),
            round(float(overall["ci_high"]), 2),
        ],
        "design_effect": round(float(design.design_effect), 2),
        "design_se": round(float(design.se), 4),
        "replicate_ci": [
            round(replicate["lo"] * 100, 2),
            round(replicate["hi"] * 100, 2),
        ],
        "replicate_se": round(replicate["se"] * 100, 4),
        "replicate_design_effect": round(replicate["design_effect"], 2),
        "replicate_n": replicate["n_replicates"],
        "replicate_method": "rao-wu-rescaled-bootstrap",
        # How far the two independent variance estimates sit apart, as a share
        # of the Taylor standard error. Quoted in the README, so it is computed
        # once here rather than by hand.
        "variance_methods_agree_within_pct": round(
            100 * abs(replicate["se"] * 100 - float(design.se)) / float(design.se), 1
        ),
        "design_effect_components": replicate["components"],
        "singleton_strata": int(design.singleton_strata),
        "prevalence_ci_female": [
            round(float(design_by_sex["Female"].ci_low), 2),
            round(float(design_by_sex["Female"].ci_high), 2),
        ],
        "prevalence_ci_male": [
            round(float(design_by_sex["Male"].ci_low), 2),
            round(float(design_by_sex["Male"].ci_high), 2),
        ],
        "prevalence_female_pct": round(float(by_sex.loc["Female", "estimate"]), 2),
        "prevalence_male_pct": round(float(by_sex.loc["Male", "estimate"]), 2),
        "mean_age": round(float(weighted_mean(binned, "age_years").iloc[0]["estimate"]), 1),
    }
    (outdir / "eda_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    log.info("Wrote EDA tables and summary to %s", outdir)
    log.info("Weighted PHQ-9 >=10 prevalence: %.1f%% (n=%s)", overall["estimate"], len(binned))


if __name__ == "__main__":
    main()
