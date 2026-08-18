"""Orchestrates the full data pipeline: download -> validate -> clean -> merge.

Produces:
  - data/interim/cleaned_<cycle>.parquet   (one per cycle)
  - data/processed/analytical_dataset.parquet  (pooled)
  - data/processed/missingness_report.csv
  - data/processed/dataset_metadata.json
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from src.data import clean, download, medications, merge
from src.data.files import (
    interim_file,
    missingness_report,
    processed_dataset,
    processed_metadata,
)
from src.utils.config import get_config, set_random_seed
from src.utils.logging import get_logger

log = get_logger(__name__)


def write_missingness_report(pooled: pd.DataFrame) -> None:
    report = (
        pooled.isna()
        .mean()
        .round(4)
        .rename("missing_fraction")
        .to_frame()
        .assign(n_valid=pooled.notna().sum(), n_total=len(pooled))
    )
    report.to_csv(missingness_report())


def write_metadata(pooled: pd.DataFrame, n_phq_valid: int, cfg) -> None:
    metadata = {
        "pipeline": "download -> validate -> clean -> merge",
        "cycles": cfg.cycle_labels(),
        "analytic_cycles": cfg.analytic_cycle_labels(),
        "n_respondents": int(len(pooled)),
        "n_phq_complete": int(n_phq_valid),
        "columns": sorted(pooled.columns),
        "target": {
            "name": "phq_elevated",
            "definition": "PHQ-9 total score >= 10 (complete-case only)",
            "source": "DPQ010-DPQ090",
        },
        "pooled_weight": cfg.pooled_weight_basis or "duration-scaled survey weights",
    }
    processed_metadata().write_text(json.dumps(metadata, indent=2, sort_keys=True))


def build_dataset(force_download: bool = False) -> pd.DataFrame:
    cfg = get_config()
    set_random_seed(cfg.seed)

    download.download_all(cfg, skip_existing=not force_download)

    frames = []
    for cycle in cfg.cycles:
        log.info("Cleaning cycle %s...", cycle.label)
        frame = clean.clean_cycle(cfg, cycle)
        path = interim_file(cycle)
        frame.to_parquet(path, index=False)
        log.info("Wrote %s (%s rows)", path, len(frame))
        frames.append(frame)

    pooled = merge.merge_cycles(cfg, frames)

    # Prescription records are one row per medication, so they are classified
    # and collapsed to a person-level indicator before joining. A left join
    # leaves NaN for respondents absent from the prescription file, which is
    # the honest encoding: not answering is not the same as answering "no".
    meds = medications.build(list(cfg.cycles))
    if not meds.empty:
        pooled = pooled.merge(
            meds[["SEQN", "antidepressant_use"]], on="SEQN", how="left"
        )
        log.info(
            "Joined antidepressant use for %.1f%% of respondents",
            100 * pooled["antidepressant_use"].notna().mean(),
        )

    pooled.to_parquet(processed_dataset(), index=False)
    write_missingness_report(pooled)
    write_metadata(pooled, int(pooled["phq_score"].notna().sum()), cfg)
    log.info("Processed dataset written to %s", processed_dataset())
    return pooled


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the analytical dataset from raw NHANES files.")
    parser.add_argument("--force-download", action="store_true", help="Re-download all raw files.")
    args = parser.parse_args(argv)
    pooled = build_dataset(force_download=args.force_download)
    n_pos = int(pooled["phq_elevated"].sum())
    n_valid = int(pooled["phq_elevated"].notna().sum())
    log.info(
        "Done. %s respondents total; %s with valid PHQ-9 target; %s elevated (%.1f%%).",
        len(pooled),
        n_valid,
        n_pos,
        100 * n_pos / n_valid if n_valid else float("nan"),
    )


if __name__ == "__main__":
    main()
