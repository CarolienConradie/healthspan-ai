# Final Review Checklist

Checklist covering the implementation plan (§8 milestones and the 9-page
application spec). Status reflects the state of the repository at the end of
Phase 9.

## 1. Scaffolding

- [x] `pyproject.toml` with dependencies (numpy, pandas, scikit-learn, lightgbm,
      shap, statsmodels, fastapi, uvicorn, pydantic) and `dev` extras (pytest, ruff).
- [x] Directory skeleton: `src/{data,features,analysis,models,utils}`,
      `app/{backend,frontend}`, `tests/`, `configs/`, `docs/`, `reports/`, `data/`.
- [x] `.gitignore` (data/raw, processed, artifacts, node_modules, venv).
- [x] `.env.example`, `requirements.txt`.

## 2. Data pipeline

- [x] Download + sha256 manifest for 8 cycles (2005-2006 … 2017-2020 pre-pandemic).
- [x] Per-cycle validation (`read_xpt` tiny-zero fix, expected columns, fail-loud).
- [x] Cleaning/harmonisation: sleep (`SLD010H` → `SLD012`), smoking, alcohol,
      diabetes (`Borderline` preserved), missing codes (77/99).
- [x] SEQN merge, cycle gating via `configs/variables.yaml`, strict schema check.
- [x] `data/processed/analytical_dataset.parquet` (48,981 rows × 63 cols),
      `missingness_report.csv`, `dataset_metadata.json`.
- [x] No target leakage: DPQ030 excluded, PHQ-9 computed from 9 items,
      complete-case outcome only.

## 3. EDA + statistics

- [x] Weighted EDA tables (`reports/eda/*.csv`) and summary JSON.
- [x] 8 publication-style figures (`reports/figures/*.png`).
- [x] Weighted logistic: univariate ORs, adjusted model, interactions.
- [x] Weight normalisation fix (frequency weights rescaled to analytic N).
- [x] Findings document: `reports/research_report/eda_statistics_findings.md`.

## 4. ML

- [x] Feature engineering (`src/features/build_features.py`) — no leakage,
      36 features, GPAQ MET-minutes/week.
- [x] Three models: logistic, random forest, LightGBM.
- [x] Stratified 80/20 split, 5-fold CV inside train only, fixed seeds.
- [x] Full metric suite (ROC-AUC, PR-AUC, precision, recall, F1, accuracy,
      balanced accuracy, Brier) + ROC/PR/calibration/confusion plots.
- [x] Isotonic calibration (cross-fit on train, no leakage).
- [x] SHAP: TreeExplainer (LightGBM), LinearExplainer (logistic), global + local.
- [x] Model cards: `reports/model_cards/model_cards.md`.

## 5. Fairness / sex-aware modelling

- [x] Subgroup performance by sex / age / education / income.
- [x] Sample-size warnings (n < 100, positives < 20) — none triggered.
- [x] Documented calibration gap for low-income / low-education groups.
- [x] **Sex treated separately**: dedicated calibrated logistic per sex
      (`src/models/sex_models.py`, `logistic_{female,male}*.joblib`).
- [x] API dispatches to the sex-specific model on the profile's sex
      (`app/backend/inference.py`); contract test asserts female vs male results differ.
- [x] Sex-stratified adjusted ORs: `reports/eda/adjusted_model_{female,male}.csv`.

## 6. Application (9 pages)

| Page | Route | Backend endpoint | Status |
|---|---|---|---|
| Home | `/` | `/api/dataset` | [x] |
| Explorer | `/explorer` | `/api/explorer` | [x] |
| Models | `/models` | `/api/models/summary`, `/api/models/metrics` | [x] |
| Fairness | `/fairness` | `/api/models/fairness` | [x] |
| Predict (with explanations) | `/predict` | `/api/predict` | [x] |
| Research | `/research` | `/api/research` | [x] |
| Methodology | `/methodology` | `/api/methodology` | [x] |
| Ethics | `/ethics` | `/api/ethics` | [x] |
| Data / importance | `/data` | `/api/dataset`, `/api/models/importance` | [x] |

- [x] FastAPI backend with CORS, Pydantic validation, `Literal` categorical choices.
- [x] React + TypeScript + Tailwind SPA; Vite dev proxy to backend.
- [x] End-to-end verified (predict + explanation on a live server).

## 7. Tests + quality

- [x] `pytest`: 48 tests (pipeline, EDA/stats, features/models, app contracts).
- [x] `ruff check` clean across `src/`, `app/`, `tests/`.
- [x] Frontend `tsc` + `vite build` clean.

## 8. Docs + deployment

- [x] README with setup, usage, results, limitations.
- [x] `docs/implementation_plan.md`, `docs/dataset_selection.md`.
- [x] Deployment configs: `render.yaml` (backend), `app/frontend/vercel.json`,
      `.github/workflows/ci.yml`.
- [ ] Not deployed to a live URL (out of scope until requested).

## 9. Review against spec

- [x] Free, reproducible, portfolio-quality; no paid services.
- [x] Population-level language ("estimated likelihood", never "diagnosis").
- [x] Research/education disclaimer throughout (backend, frontend, docs).
- [x] Verified thresholds against official sources (PHQ-9 ≥ 10, Kroenke 2001).
- [x] No target leakage; documented limitations.

## Known limitations (accepted for v1)

- Model fitted unweighted; weighted SEs not PSU/strata cluster-adjusted.
- Biomarkers (HbA1c, HDL, hs-CRP, grip) and labor-force status added to the pooled
  dataset for the Data/Explorer pages but not yet used as ML features.
- `sleep_hours_weekend` (2017-2018 only) excluded from models.
- Port 8001 must be free (or proxy target updated) to run backend + frontend together.
