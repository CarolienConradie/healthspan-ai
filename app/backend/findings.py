"""Findings page data, computed from the analysis artifacts.

The narrative numbers on this page were previously hard-coded in ``content.py``
and drifted the moment anything was re-estimated — the page was still quoting
odds ratios from a superseded run. Everything here is derived from the files the
pipeline actually writes (``reports/eda/*.csv`` and the model artifacts), so the
page cannot disagree with the model it describes.

Cached on the mtimes of its inputs, like the explorer.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.eda import OUTCOME, add_bins, complete_case_outcome, weighted_proportion
from src.analysis.ranking import build_ranking, category_summary
from src.data.files import processed_dataset
from src.utils.config import config_path, get_config
from src.utils.paths import model_artifacts_dir, reports_dir

SEXES = ("Female", "Male")

# Terms surfaced on the findings page, in the order they are discussed, with the
# label the reader sees. Keyed by the statsmodels term name.
EFFECT_TERMS: list[tuple[str, str, str]] = [
    ("C(told_trouble_sleeping)[T.Yes]", "Told: trouble sleeping", "risk"),
    ("C(smoking_status)[T.Not at all]", "Not currently smoking", "protective"),
    ("C(education)[T.College graduate or above]", "College degree", "protective"),
    ("pa_any_active", "Any physical activity", "protective"),
    ("condition_count", "Per chronic condition", "risk"),
    ("poverty_income_ratio", "Per income-to-poverty unit", "protective"),
]

SLEEP_ORDER = ["<6h", "6-7h", "7-8h", "8-9h", ">=9h"]
PIR_ORDER = ["<1.0", "1.0-1.99", "2.0-2.99", "3.0-3.99", ">=4.0"]


def _cache_key() -> tuple[int, ...]:
    paths: list[Path] = [
        processed_dataset(),
        config_path(),
        model_artifacts_dir() / "metrics.json",
        model_artifacts_dir() / "temporal_metrics.json",
        model_artifacts_dir() / "sex_models_metrics.json",
        reports_dir() / "eda" / "treatment_gap.json",
        *(reports_dir() / "eda" / f"adjusted_model_{s.lower()}.csv" for s in SEXES),
    ]
    return tuple(int(p.stat().st_mtime_ns) if p.exists() else 0 for p in paths)


def _read_report(name: str) -> dict:
    path = reports_dir() / "eda" / name
    return json.loads(path.read_text()) if path.exists() else {}


def _read_json(name: str) -> dict:
    path = model_artifacts_dir() / name
    return json.loads(path.read_text()) if path.exists() else {}


@lru_cache(maxsize=1)
def _frame(version: tuple) -> pd.DataFrame:
    raw = pd.read_parquet(processed_dataset())
    raw = raw[raw["cycle"].isin(get_config().analytic_cycle_labels())]
    return add_bins(complete_case_outcome(raw))


def _by_group(df: pd.DataFrame, column: str, order: list[str]) -> list[dict]:
    """Weighted prevalence for one grouping, per sex, in a fixed category order."""
    rows: dict[str, dict] = {}
    for sex in SEXES:
        result = weighted_proportion(df[df["sex"] == sex], OUTCOME, column)
        for label, estimate in result["estimate"].items():
            rows.setdefault(str(label), {"group": str(label)})[sex.lower()] = round(
                float(estimate), 1
            )
    return [rows[key] for key in order if key in rows]


def _effects() -> list[dict]:
    tables = {}
    for sex in SEXES:
        path = reports_dir() / "eda" / f"adjusted_model_{sex.lower()}.csv"
        if path.exists():
            tables[sex] = pd.read_csv(path).set_index("term")

    effects = []
    for term, label, direction in EFFECT_TERMS:
        entry: dict = {"label": label, "direction": direction}
        for sex, table in tables.items():
            if term in table.index:
                row = table.loc[term]
                entry[sex.lower()] = {
                    "or": round(float(row["or"]), 3),
                    "lo": round(float(row["ci_low"]), 3),
                    "hi": round(float(row["ci_high"]), 3),
                    "p": float(row["pvalue"]),
                }
        if len(entry) > 2:
            effects.append(entry)
    return effects


@lru_cache(maxsize=1)
def _build(version: tuple) -> dict:
    df = _frame(version)
    metrics = _read_json("metrics.json")
    temporal = _read_json("temporal_metrics.json")
    sex_models = _read_json("sex_models_metrics.json")

    weight = df["sample_weight"]
    headline = {
        "n_respondents": int(len(df)),
        "n_elevated": int(df[OUTCOME].sum()),
        "weighted_prevalence": round(float(np.average(df[OUTCOME], weights=weight)) * 100, 2),
        "cycles": get_config().analytic_cycle_labels(),
        "years": get_config().pooled_total_years,
    }
    for sex in SEXES:
        sub = df[df["sex"] == sex]
        headline[f"prevalence_{sex.lower()}"] = round(
            float(np.average(sub[OUTCOME], weights=sub["sample_weight"])) * 100, 1
        )

    models = []
    for name in ("logistic", "random_forest", "lightgbm"):
        block = metrics.get(name)
        if not block:
            continue
        models.append(
            {
                "name": name,
                "roc_auc": round(block["roc_auc"]["point"], 3),
                "lo": round(block["roc_auc"]["lo"], 3),
                "hi": round(block["roc_auc"]["hi"], 3),
                "pr_auc": round(block["pr_auc"]["point"], 3),
                "sensitivity_default": round(
                    block["operating_points"]["default"]["sensitivity"] * 100, 1
                ),
                "sensitivity_tuned": round(
                    block["operating_points"]["target_sensitivity"]["sensitivity"] * 100, 1
                ),
                "ppv_tuned": round(block["operating_points"]["target_sensitivity"]["ppv"], 3),
                "threshold": round(
                    block["operating_points"]["target_sensitivity"]["threshold"], 4
                ),
            }
        )

    # Factor ranking with fragility attached. Built here rather than in the
    # pipeline so it always reflects the current adjusted models.
    ranking_tables = {}
    for sex in SEXES:
        path = reports_dir() / "eda" / f"adjusted_model_{sex.lower()}.csv"
        if path.exists():
            ranking_tables[sex] = pd.read_csv(path)
    if ranking_tables:
        ranked = build_ranking(ranking_tables)
        ranking = ranked.to_dict("records")
        categories = category_summary(ranked)
    else:
        ranking, categories = [], {}

    temporal_models = temporal.get("models", {})
    return {
        "headline": headline,
        "effects": _effects(),
        "ranking": ranking,
        "categories": categories,
        "sleep": _by_group(df, "sleep_bin", SLEEP_ORDER),
        "income": _by_group(df, "pir_bin", PIR_ORDER),
        "models": models,
        "delong": metrics.get("_delong", {}),
        "temporal": {
            name: {
                "roc_auc": round(block["temporal_roc_auc"]["point"], 3),
                "drop": round(block["auc_drop_vs_random"], 3),
            }
            for name, block in temporal_models.items()
        },
        "treatment_gap": _read_report("treatment_gap.json"),
        "deployed": {
            sex.lower(): {
                "roc_auc": round(sex_models[sex]["roc_auc"], 3),
                "calibration": sex_models[sex]["calibration_method"],
            }
            for sex in SEXES
            if sex in sex_models
        },
    }


def findings() -> dict:
    return _build(_cache_key())
