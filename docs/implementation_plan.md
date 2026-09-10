# HealthSpan AI — Implementation Plan

> **Historical document.** This is the plan as written at the start of the
> project, kept because it records what was intended and why. It is *not* a
> description of what was built, and several decisions below were reversed by
> what the data turned out to be. Where it and the code disagree, the code and
> `configs/` are right.
>
> The main departures:
>
> | Planned here | What shipped | Why |
> |---|---|---|
> | 2007–2018, 6 cycles | 2005–March 2020, 7 analytic cycles of 9 downloaded | 2005–2006 adds the PHQ-9 at the cost of physical activity; the pre-pandemic file extends coverage |
> | 2019–2020 pre-pandemic excluded | **Included** as an analytic cycle; **2017–2018 excluded** instead | The pre-pandemic file already contains the 2017–2018 respondents — pooling both double-counts them |
> | Pooled weights `WTMEC2YR / 6` | Duration-scaled over 15.2 analytic years, `WTMECPRP` for the pre-pandemic file | Cycles are no longer equal length |
> | Model fitted unweighted | Weights applied to estimation *and* fitting; design-based variance on PSU/strata | Naive intervals were ~26% too narrow at a design effect of 2.6 |
> | 9-page application | 7 pages; Methodology, Ethics and Data merged into one Methods page | Nine items with overlapping pairs was not navigable |
> | `src/analysis/statistics.py`, `src/analysis/subgroup_analysis.py` | `src/analysis/stats.py`, `src/models/fairness.py` | Renamed during the build |
>
> Current state: [dataset selection](dataset_selection.md) for the data design,
> the [README](../README.md) for results, and
> [`spec_checklist.md`](spec_checklist.md) for what was delivered.

## 1. Discovery Summary (Phase 1)

- Repository is **empty** (fresh start). No existing code, config, or conventions to preserve.
- Environment verified: Python 3.13.5 (Anaconda), Node v24.3.0, npm 11.4.2, Poetry available, Docker available, git 2.50.
- Not a git repo yet — will be initialised during scaffolding.

## 2. Verified Data Facts (Phase 2)

All facts below were confirmed against official CDC/NCHS NHANES documentation pages (fetched live):

| Fact | Confirmed value | Source |
|---|---|---|
| Depression screener | PHQ-9, 9 items `DPQ010`–`DPQ090`, each 0–3; total 0–27 computed only for complete responses | DPQ_J codebook |
| Elevated-symptom threshold | PHQ-9 total **≥ 10** (moderate severity; Kroenke et al. 2001) | DPQ_J references; Kroenke 2001 |
| DPQ public file | Adults **18+ only** (youth 12–17 via RDC) | DPQ_J eligible sample |
| Sleep 2007–2016 | `SLD010H` — usual hours sleep on weekdays/workdays (range 1–12) | SLQ_E–I |
| Sleep 2017–2018 | `SLD012` (weekday hours, derived), `SLD013` (weekend hours); codes 2=<3h, 14=≥14h | SLQ_J |
| Physical activity | `PAQ605`–`PAD680` (GPAQ-based) identical 2007–2018; MET scores in appendix (vigorous=8, moderate=4, walking=4) | PAQ_E, PAQ_J |
| Sedentary time | `PAD680` — minutes sitting on typical day, 2007–2018 | PAQ_E, PAQ_J |
| Blood pressure | `BPXSY1`/`BPXDI1` (3 readings) identical 2007–2018 (2019+ uses BPXOS* — excluded) | BPX_J |
| Demographics | `RIDAGEYR` (top-coded 80), `RIAGENDR`, `RIDRETH1`, `DMDEDUC2` (20+), `DMDMARTL` (20+), `INDFMPIR`, `WTMEC2YR`, `SDMVPSU`, `SDMVSTRA` | DEMO_J |
| Chronic conditions | `MCQ010` (asthma), `MCQ160{A..N}` (arthritis, CHF, CHD, angina, MI, stroke, emphysema, chronic bronchitis, liver, thyroid, gout), `MCQ220` (cancer) — **letter mapping consistent 2007–2018** | MCQ_E, MCQ_J |
| Diabetes | `DIQ010` (ever told diabetes) | DIQ_J |
| Smoking | `SMQ040` (status: every day/some days/not at all) | SMQ_J |
| Alcohol | `ALQ101`, `ALQ120`, `ALQ130` | ALQ_J |
| Body composition | `BMXBMI`, `BMXWAIST` | BMX_J |
| Download endpoint | `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{FILE}.XPT` — returns HTTP 200 | live curl check |

### Dataset-selection decisions

- **Cycles:** NHANES **2007–2018 (6 cycles: E,F,G,H,I,J)**. Rationale: consistent PAQ/DPQ/BPX variable definitions across all six; large pooled sample (~30k adults 20+) for robust subgroup and interaction analysis; harmonisation of the sleep variable is the only structural change and is well precedented in published work.
- **Exclusion rationale:** cycles 1999–2006 excluded (PAQ structure differs pre-2007); 2019–2020 prepandemic excluded (BPX variable naming changed to `BPXOS*`, PAQ/PAD680 changes, and it is a "P_" special release with different sample design).
- **Cohort:** adults **20+** — matches `DMDEDUC2`/`DMDMARTL` availability and the DPQ 18+ public file.
- **Sleep harmonisation:** `SLD010H` for 2007–2016; `SLD012` (weekday) for 2017–2018, matching the weekday framing of `SLD010H`. Documented as a limitation; a weekday/weekend weighted average is available as a sensitivity feature for 2017–2018 only.
- **Laboratory data:** excluded in v1 (glucose, cholesterol) — they would add cross-cycle harmonisation cost with limited scientific gain for this specific research question; documented as an out-of-scope extension.
- **Weights:** 2-year MEC weights `WTMEC2YR`; pooled analyses use `WTMEC2YR / n_cycles` per NHANES Analytic Guidelines.
- **Target:** binary `PHQ9>=10`; requires all 9 DPQ items non-missing (matches official scoring guidance). No imputation of the target.

## 3. Architecture

```text
NHANES .XPT (public) -> raw/ (unmodified, hashed) -> validate -> interim/
  -> clean/harmonise per-cycle -> merge on SEQN -> features/
  -> analytical dataset (processed/*.parquet)
  -> statistics -> models -> explainability
  -> FastAPI backend -> React + TS + Tailwind frontend
```

Layered data dirs: `data/{raw,interim,processed,external}`. Raw files never modified; source metadata (URL, cycle, download date, sha256) recorded in a manifest.

## 4. Module Map

| Module | Responsibility |
|---|---|
| `src/utils/config.py` | Central config (cycles, file lists, variable mappings, paths) loaded from YAML/TOML + env overrides |
| `src/utils/logging.py` | Structured logging setup |
| `src/utils/paths.py` | Centralised path resolution |
| `src/data/download.py` | Fetch `.XPT`, retry/backoff, sha256, manifest, `--check` mode |
| `src/data/validate.py` | Expected-column validation per cycle; fail-loud diagnostics |
| `src/data/clean.py` | Codebook recodes, missing-code handling, per-variable cleaning |
| `src/data/merge.py` | SEQN joins, duplicate detection, weighted pooled sample construction |
| `src/data/build_dataset.py` | Orchestrator: raw -> processed parquet + provenance |
| `src/features/build_features.py` | Sleep/PA/sedentary/BMI/SES/health features + interactions (no leakage) |
| `src/models/train.py` | Logistic regression, Random Forest, LightGBM; CV + tuning |
| `src/models/evaluate.py` | Full metric suite, ROC/PR/calibration, model-comparison table |
| `src/models/calibrate.py` | Platt/isotonic calibration, Brier before/after |
| `src/models/explain.py` | SHAP global + local, saved artifacts |
| `src/analysis/statistics.py` | Survey-weighted descriptives, logistic regression, interactions, nonlinearity |
| `src/analysis/subgroup_analysis.py` | Fairness evaluation by age/sex/income/education |
| `tests/` | Pipeline, features, target, models, app contract tests |
| `app/backend` | FastAPI: dataset endpoints, prediction, SHAP explanations, model metrics |
| `app/frontend` | React + TS + Tailwind: 9 pages per spec |
| `docs/` | Methodology, data dictionary, ethics, limitations, dataset selection |
| `reports/` | Figures, model cards, research report |

## 5. Model Stack

- **Baseline:** Logistic Regression (scaled, L2) — interpretable, coefficients + CIs.
- **Ensemble 1:** Random Forest (sklearn).
- **Ensemble 2:** LightGBM (pinned version; reproducible, fast on ~30k rows).
- **Explainability:** SHAP (TreeExplainer for LightGBM; LinearExplainer for LR).
- All with fixed seeds, stratified train/val/test, 5-fold CV within train only, resampling (SMOTE/RandomOverSampler) applied **inside folds only** to prevent leakage.
- Metrics: ROC-AUC, PR-AUC, precision, recall, F1, accuracy, balanced accuracy, Brier; calibration curves pre/post adjustment.

## 6. Application (per spec, 9 pages)

React + TypeScript + Tailwind frontend; FastAPI backend exposing:
`/api/dataset`, `/api/explorer`, `/api/models/summary`, `/api/models/metrics`, `/api/predict` (synthetic profiles), `/api/explain`, `/api/research`, `/api/methodology`, `/api/ethics`.

## 7. Deployment (free tiers only)

- Frontend: Vercel free tier. Backend: Render/Railway free tier (verify at deploy time). Docs: GitHub Pages. GitHub Actions for CI (`pytest` + `ruff`).
- Verified-free fallback: Streamlit Community Cloud.

## 8. Phase Plan & Milestones

1. **Scaffolding:** git init, pyproject, requirements, env files, config, directory skeleton.
2. **Data pipeline:** download + validate + clean + merge for all 6 cycles; build processed Parquet + provenance manifest.
3. **EDA + statistics:** notebooks + reusable plotting module; publication-quality figures; weighted descriptives; interaction analyses.
4. **ML:** features, models, evaluation, calibration, SHAP; model cards.
5. **Fairness:** subgroup evaluation with sample-size warnings.
6. **App:** FastAPI backend, then React frontend (9 pages).
7. **Tests + quality:** pytest suite, ruff, type checking, CI.
8. **Docs + deployment:** README, docs, deployment configs.
9. **Review against checklist (§27 of spec).**

## 9. Open Decisions

- Cycle span (recommend 2007–2018, 6 cycles).
- Application stack commitment (React+FastAPI vs Streamlit fallback).
- Whether lab biomarkers are wanted in a later pass.
