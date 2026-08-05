# HealthSpan AI

An explainable machine-learning platform exploring how sleep, physical activity,
lifestyle, socioeconomic position and health relate to **elevated depressive
symptoms** (PHQ-9 ≥ 10) among US adults, built entirely with free, public
[NHANES](https://www.cdc.gov/nchs/nhanes/) data (2005–2023). Models and headline
statistics are trained on the 2005–2020 cycles (8 cycles); the 2021–2023 cycle
is carried as a dataset-only reference surface in the Explorer, whose redesigned
sleep and physical-activity items are not comparable with earlier cycles.

**Research and education only. This is not medical advice and never outputs a
diagnosis.**

## Pipeline

```
NHANES .XPT (public) -> raw/ -> validate -> interim/ -> clean/harmonise
  -> merge on SEQN -> processed/analytical_dataset.parquet
  -> EDA + weighted statistics -> models (LR / RF / LightGBM)
  -> calibration + SHAP -> model cards
  -> FastAPI backend -> React + TypeScript + Tailwind frontend
```

## Key results

- Weighted prevalence of elevated depressive symptoms: **7.9%** (CI 7.54–8.21);
  women **9.8%** vs men **5.8%**.
- Being told by a doctor you have trouble sleeping is the strongest adjusted
  association in both sexes (**women OR 3.51, men OR 5.28**).
- Income is the next-strongest driver: prevalence is 3-4x higher below the
  poverty line (PIR <1.0: women 20.0% vs men 12.1%; ≥4.0: 5.2% / 2.9%).
- Each extra chronic condition: adjusted OR 1.24 (women) / 1.31 (men).
- Sleep is **U-shaped** (a supporting, not the strongest, factor): <6h → 15.4%
  women / 7.6% men, 7–8h → 6.6% / 4.3%, ≥9h → 15.3% / 11.5%.
- Any physical activity is similarly protective in both sexes (adjusted OR 0.71
  for women vs 0.74 for men).
- Deployed model: isotonic-calibrated logistic regression, **ROC-AUC 0.80**,
  PR-AUC 0.31, Brier 0.071 on the held-out test (n = 8,404).
- **Sex is treated separately**: a dedicated calibrated model is fit for women
  (ROC-AUC 0.81) and men (ROC-AUC 0.79), and the API dispatches to the model
  matching the profile's sex.

Full details: `reports/research_report/eda_statistics_findings.md` and
`reports/model_cards/model_cards.md`.

## Getting started

### 1. Environment

Python ≥ 3.11 with the dependencies in `pyproject.toml` / `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Build the data (optional — artefacts already generated)

```bash
healthspan-build          # download + validate + clean + merge all cycles
healthspan-eda            # weighted EDA tables and charts
python -m src.analysis.run_stats
```

### 3. Train and evaluate

```bash
python -m src.models.train       # LR / RF / LightGBM, CV + test split
python -m src.models.evaluate    # metric table + ROC/PR/calibration plots
python -m src.models.calibrate   # isotonic calibration
python -m src.models.sex_models  # sex-specific calibrated models (deployed)
python -m src.models.explain     # SHAP global + local
python -m src.models.fairness    # subgroup performance
```

### 4. Run the app

Backend (FastAPI):

```bash
python -m uvicorn app.backend.main:app --port 8001
```

Frontend (Vite dev server, proxies `/api` to `:8001`):

```bash
cd app/frontend
npm install
npm run dev
```

Open http://localhost:5176.

## Tests & quality

```bash
ruff check src/ app/ tests/
pytest tests -q -p no:warnings
npm run build          # type-check + production build (app/frontend)
```

## Project layout

- `src/data` — download, validate, clean, merge (raw → processed parquet).
- `src/features` — no-leakage feature engineering (PA MET-minutes, conditions).
- `src/analysis` — weighted EDA + statistics (prevalence, ORs, interactions).
- `src/models` — training, evaluation, calibration, SHAP, fairness.
- `app/backend` — FastAPI API (dataset, explorer, predict, explain, content).
- `app/frontend` — React + TS + Tailwind SPA (9 pages).
- `configs/` — pipeline + variable definitions (cycle gating, recodes).
- `docs/` — implementation plan, dataset selection, ethics, checklist.
- `reports/` — figures, model cards, research report.
- `artifacts/` — trained models, metrics, SHAP outputs (git-ignored).

## Deployment (free tiers)

- Frontend: Vercel (see `app/frontend/vercel.json`; set `VITE_API_BASE` to the API URL).
- Backend: Render free web service via `render.yaml` (or Railway/Deta).
- CI: GitHub Actions `.github/workflows/ci.yml` (ruff + pytest + frontend build).

## Limitations

- Cross-sectional, self-reported NHANES data — associations, not causation.
- Model fitted unweighted; SEs are weighted approximations, not PSU/strata-adjusted.
- PHQ-9 ≥ 10 indicates elevated symptoms, not a clinical diagnosis.
- Class imbalance (8.9% positive) → modest PR-AUC despite good ROC-AUC.
- Calibration is worse for low-income and less-educated subgroups (see model card).

## Sources

- NHANES 2005–2023 public data, CDC/NCHS (models trained on 2005–2020).
- Kroenke K, Spitzer RL, Williams JB. The PHQ-9. *J Gen Intern Med.* 2001;16(9):606–613.
