"""Chart rendering for the EDA report (matplotlib/seaborn, Agg backend).

Women and men are analysed as separate populations, so each findings chart is
rendered as a Female / Male pair of panels rather than a pooled estimate.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.analysis.eda import (
    OUTCOME,
    add_bins,
    complete_case_outcome,
    weighted_proportion,
)

_PALETTE = "viridis"
SEXES = ("Female", "Male")
_SEX_COLORS = {"Female": "tab:orange", "Male": "tab:blue"}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.bbox"] = "tight"


def _errorbar(ax, x, table, color="tab:blue", label=None):
    ax.errorbar(
        x,
        table["estimate"],
        yerr=[
            table["estimate"] - table["ci_low"],
            table["ci_high"] - table["estimate"],
        ],
        fmt="o",
        color=color,
        markersize=5,
        capsize=3,
        label=label,
    )


def _panel(ax, df, sex, grouping, title, xlabel, ylim, xtick_rotation=0):
    table = weighted_proportion(df[df["sex"] == sex], OUTCOME, grouping)
    x = np.arange(len(table))
    color = _SEX_COLORS[sex]
    ax.bar(x, table["estimate"], color=sns.color_palette(_PALETTE, len(table)), alpha=0.85)
    _errorbar(ax, x, table, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in table.index], rotation=xtick_rotation)
    ax.set_ylabel("Elevated depressive symptoms (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(f"{title} — {sex}")
    ax.set_ylim(0, ylim)
    return table


def _sex_panels(df, grouping, title, xlabel, ylim, xtick_rotation=0, figsize=(13, 4)):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, sex in zip(axes, SEXES, strict=True):
        _panel(ax, df, sex, grouping, title, xlabel, ylim, xtick_rotation)
    fig.tight_layout()
    return fig


def phq_prevalence_by_cycle(df: pd.DataFrame) -> plt.Figure:
    return _sex_panels(
        df, "cycle", "PHQ-9 >= 10 prevalence by survey cycle", "Cycle", ylim=30
    )


def sleep_vs_phq(df: pd.DataFrame) -> plt.Figure:
    return _sex_panels(
        df, "sleep_bin", "Elevated depressive symptoms by usual sleep duration",
        "Usual hours of sleep", ylim=30, xtick_rotation=30,
    )


def pa_vs_phq(df: pd.DataFrame) -> plt.Figure:
    domains = [
        ("Vigorous work", "pa_vigorous_work"),
        ("Moderate work", "pa_moderate_work"),
        ("Walk/Bicycle", "pa_walk_bicycle"),
        ("Vigorous recreation", "pa_vigorous_recreation"),
        ("Moderate recreation", "pa_moderate_recreation"),
    ]
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, sex in zip(axes, SEXES, strict=True):
        sub = df[df["sex"] == sex]
        recs = []
        for label, col in domains:
            for val in (0.0, 1.0):
                t = weighted_proportion(sub[sub[col].eq(val)], OUTCOME)
                recs.append({"Domain": label, "Active": bool(val == 1.0), **t.iloc[0]})
        chart = pd.DataFrame(recs)
        width = 0.38
        x = np.arange(len(domains))
        for i, (flag, color) in enumerate((("Active", "tab:green"), ("Inactive", "tab:red"))):
            p = chart[chart["Active"] == (flag == "Active")]
            ax.bar(x + (i - 0.5) * width, p["estimate"].values, width, color=color,
                   label=flag, alpha=0.85)
            _errorbar(ax, x + (i - 0.5) * width, p.reset_index(drop=True), color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([d[0] for d in domains], rotation=15, ha="right")
        ax.set_ylabel("Elevated depressive symptoms (%)")
        ax.set_title(f"Physical activity domains — {sex}")
        ax.legend(title="Meets activity")
        ax.set_ylim(0, 30)
    fig.tight_layout()
    return fig


def lifestyle_vs_phq(df: pd.DataFrame) -> plt.Figure:
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, sex in enumerate(SEXES):
        sub = df[df["sex"] == sex]
        smk = weighted_proportion(sub, OUTCOME, "smoking_status")
        x = np.arange(len(smk))
        axes[row, 0].bar(x, smk["estimate"],
                         color=sns.color_palette(_PALETTE, len(smk)), alpha=0.85)
        _errorbar(axes[row, 0], x, smk, color=_SEX_COLORS[sex])
        axes[row, 0].set_xticks(x)
        axes[row, 0].set_xticklabels([str(i) for i in smk.index], rotation=12)
        axes[row, 0].set_ylabel("Elevated depressive symptoms (%)")
        axes[row, 0].set_title(f"Smoking status — {sex}")
        axes[row, 0].set_ylim(0, 35)

        drink = weighted_proportion(sub, OUTCOME, "drinking_frequency")
        x = np.arange(len(drink))
        axes[row, 1].bar(x, drink["estimate"],
                         color=sns.color_palette(_PALETTE, len(drink)), alpha=0.85)
        _errorbar(axes[row, 1], x, drink, color=_SEX_COLORS[sex])
        axes[row, 1].set_xticks(x)
        axes[row, 1].set_xticklabels([str(i) for i in drink.index], rotation=45, ha="right")
        axes[row, 1].set_ylabel("Elevated depressive symptoms (%)")
        axes[row, 1].set_title(f"Drinking frequency (0=never, 1=daily, 10=1-2/yr) — {sex}")
        axes[row, 1].set_ylim(0, 35)
    fig.tight_layout()
    return fig


def demographics_vs_phq(df: pd.DataFrame) -> plt.Figure:
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, sex in enumerate(SEXES):
        for _, (ax, grouping, title) in enumerate([
            (axes[row, 0], "age_group", "Age group"),
            (axes[row, 1], "education", "Education"),
            (axes[row, 2], "pir_bin", "Income (poverty-to-income ratio)"),
        ]):
            _panel(ax, df, sex, grouping, title, grouping, ylim=35, xtick_rotation=20)
    fig.tight_layout()
    return fig


def health_vs_phq(df: pd.DataFrame) -> plt.Figure:
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, sex in enumerate(SEXES):
        for _, (ax, grouping, title) in enumerate([
            (axes[row, 0], "bmi_bin", "Body mass index"),
            (axes[row, 1], "diabetes_status", "Diabetes status"),
            (axes[row, 2], "condition_count", "Number of chronic conditions"),
        ]):
            _panel(ax, df, sex, grouping, title, grouping, ylim=40, xtick_rotation=25)
    fig.tight_layout()
    return fig


def missingness_heatmap(df: pd.DataFrame) -> plt.Figure:
    analytic = [
        c for c in df.columns
        if c not in {"SEQN", "cycle", "sample_weight", "survey_psu", "survey_strata"}
    ]
    grid = df.groupby("cycle")[analytic].apply(lambda g: g.isna().mean()).round(3)
    _style()
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(grid.T, cmap="rocket_r", ax=ax, cbar_kws={"label": "fraction missing"})
    ax.set_title("Missingness by cycle (1.0 = variable not collected in that cycle)")
    ax.set_ylabel("")
    ax.set_xlabel("")
    plt.xticks(rotation=30)
    return fig


def weighted_age_sex_chart(df: pd.DataFrame) -> plt.Figure:
    _style()
    t = df[df[OUTCOME].notna()]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for sex, color in [("Male", "tab:blue"), ("Female", "tab:orange")]:
        sub = t[t["sex"] == sex]
        tab = weighted_proportion(sub, OUTCOME, "age_group")
        x = np.arange(len(tab))
        ax.plot(x, tab["estimate"], "o-", color=color, label=sex)
        ax.fill_between(x, tab["ci_low"], tab["ci_high"], color=color, alpha=0.15)
    ax.set_xticks(np.arange(len(tab)))
    ax.set_xticklabels([str(i) for i in tab.index])
    ax.set_ylabel("Elevated depressive symptoms (%)")
    ax.set_xlabel("Age group")
    ax.set_title("Elevated depressive symptoms by age and sex")
    ax.legend()
    return fig


def render_all(df: pd.DataFrame, outdir: Path) -> list[Path]:
    """Render the full EDA chart set to `outdir` and return written paths."""
    outdir.mkdir(parents=True, exist_ok=True)
    analytic = complete_case_outcome(df)
    binned = add_bins(analytic)
    condition_cols = [c for c in binned.columns if c.startswith("condition_")]
    binned["condition_count"] = binned[condition_cols].sum(axis=1)

    charts = {
        "phq_prevalence_by_cycle.png": phq_prevalence_by_cycle(binned),
        "sleep_vs_phq.png": sleep_vs_phq(binned),
        "pa_vs_phq.png": pa_vs_phq(binned),
        "lifestyle_vs_phq.png": lifestyle_vs_phq(binned),
        "demographics_vs_phq.png": demographics_vs_phq(binned),
        "health_vs_phq.png": health_vs_phq(binned),
        "weighted_age_sex.png": weighted_age_sex_chart(binned),
        "missingness_heatmap.png": missingness_heatmap(df),
    }
    written = []
    for name, fig in charts.items():
        path = outdir / name
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written
