"""Dataset merging and pooled sample construction.

Concatenates cleaned per-cycle DataFrames on the shared schema, detects
duplicate respondents, and constructs pooled survey weights per the NHANES
Analytic Guidelines: each cycle's weight is scaled by its share of the pooled
time span, ``duration / total_years``, not by 1 / n_cycles.

The distinction matters because the cycles are not all the same length. The
2017-March 2020 pre-pandemic file covers 3.2 years and carries WTMECPRP, so it
takes 3.2 / 15.2 = 0.211 where an equal-cycle rule would give 1 / 7 = 0.143 —
a 47% difference on that file alone. See ``ProjectConfig.weight_factor``.
"""

from __future__ import annotations

import pandas as pd

from src.utils.config import ProjectConfig
from src.utils.logging import get_logger

log = get_logger(__name__)


def merge_cycles(cfg: ProjectConfig, frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        raise ValueError("No cleaned cycle frames provided.")
    # Variables available in every cycle must be present in every frame.
    # Cycle-gated variables (spec.cycles set) may be absent from some frames.
    expected_columns = {"SEQN", "cycle"} | {
        spec.clean
        for spec in cfg.variables.values()
        if spec.clean != "phq_score" and spec.cycles is None
    }
    for cycle, frame in zip(cfg.cycles, frames, strict=True):
        missing = expected_columns - set(frame.columns)
        if missing:
            raise ValueError(
                f"Cycle {cycle.label} schema mismatch: missing={sorted(missing)}"
            )

    pooled = pd.concat(frames, ignore_index=True)

    # Duplicate detection
    duplicates = pooled.duplicated(subset=["SEQN"], keep=False)
    n_duplicate_groups = int(pooled[duplicates].groupby("SEQN").ngroups)
    if duplicates.any():
        log.warning(
            "Duplicate SEQN entries found: %s rows across %s respondents. "
            "Removing duplicates (keeping first occurrence).",
            int(duplicates.sum()),
            n_duplicate_groups,
        )
        pooled = pooled.drop_duplicates(subset=["SEQN"], keep="first")

    # Missing SEQN
    n_missing_seqn = int(pooled["SEQN"].isna().sum())
    if n_missing_seqn:
        log.warning("Dropping %s rows with missing SEQN.", n_missing_seqn)
        pooled = pooled.dropna(subset=["SEQN"])

    # Pooled weights for multi-cycle analysis: each cycle's raw survey weight is
    # scaled by its time share (NCHS Analytic Guidelines; Series 2 No. 190).
    factors = {c.label: cfg.weight_factor(c.label) for c in cfg.cycles}
    pooled["sample_weight"] = pooled["sample_weight"] * pooled["cycle"].map(factors)

    pooled = pooled.sort_values("SEQN").reset_index(drop=True)
    log.info(
        "Pooled dataset: %s respondents across %s cycles; %s duplicated rows removed.",
        len(pooled),
        len(cfg.cycles),
        int(duplicates.sum()) if duplicates.any() else 0,
    )
    return pooled
