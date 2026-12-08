# HealthSpan AI

Explainable ML platform for sleep, lifestyle and depressive symptoms, built on public NHANES data — per-sex models, SHAP explanations and fairness reporting.

[![CI](https://github.com/CarolienConradie/healthspan-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/CarolienConradie/healthspan-ai/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Live demo](https://healthspan-ai-demo.vercel.app) · [Model card](reports/model_cards/model_cards.md) · [Analysis notebook](notebooks/01_exploratory_analysis.ipynb) · [Research report](reports/research_report/eda_statistics_findings.md) · [Ethics](docs/ethics.md)

> **Status: work in progress — and a personal passion project.** This is research
> I do in my own time, outside of client work, and it is ongoing rather than
> finished. The pipeline is reproducible and the committed numbers are checked
> against their artifacts by the test suite, but the model is still being
> extended, and the cohort is US-only.
>
> It is one of several projects I work on. More of them go public through
> December; any still private I am happy to walk through, or share read-only
> access to, on request.

---

A full data-science pipeline — raw survey files to a served, explainable API —
exploring how sleep, physical activity, lifestyle, socioeconomic position and
health relate to **elevated depressive symptoms** (PHQ-9 ≥ 10) among US adults,
built entirely with free, public [NHANES](https://www.cdc.gov/nchs/nhanes/) data.
Models and headline statistics use the seven analytic cycles spanning 2005–March
2020; the 2017–2018 and 2021–2023 files are carried as dataset-only reference
surfaces in the Explorer (see the data-integrity note below).

**Research and education only. This is not medical advice and never outputs a
diagnosis.**

## Highlights

Four things here that most portfolio ML projects do not do. Every number below
is read from a committed artifact by `tests/test_docs_truth.py`, which fails if
the prose and the pipeline disagree.

**1 · The fairness report measures the model that actually ships — and that
retracted a published finding.** Subgroup performance was scored on ROC-AUC,
PR-AUC and Brier, all threshold-free, while the product ships a screening
cut-off. Two consequences. Brier is bounded by the base rate, so ranking
subgroups by it largely recovers the prevalence ordering: the previously
published "calibration is worse for low-income respondents" was mostly an
artifact, and calibration-in-the-large is flat across income for women (O/E
0.98–1.12) against a Brier that falls monotonically 0.132 → 0.041. And the
disparity that *is* real was invisible — at the deployed cut-off, sensitivity
for women runs **0.92 [0.86–0.96] below the poverty line to 0.45 [0.27–0.68] at
PIR ≥ 4.0**, with flag rates of 68% and 16%. The intervals do not overlap. No
single threshold removes it; equalising sensitivity requires unequal cut-offs.
The retraction is written into the model card, the ethics document and the UI,
with a test that fails if the old claim returns.

**2 · Two independent variance estimators, and they agree.** A Rao–Wu rescaled
bootstrap over the PSUs closes a limitation this project had been documenting
("replicate-weight variance is not implemented") and cross-checks the existing
Taylor linearization: **SE 0.2238 vs 0.2120, CI 7.34–8.23 vs 7.37–8.20, 5.3%
apart**. It also splits the design effect of 2.6 into 1.86 from unequal
weighting and 1.25 from clustering. The same 200 replicate refits per sex put a
design-based interval on **every served prediction** — the one number a reader
looks at, which previously travelled alone.

**3 · A transport test that declines to claim its own headline.** Ten of the
model's 36 features do not exist in the 2021–23 cycle, which redesigned its
sleep and activity questionnaires — including `told_trouble_sleeping`, the
strongest adjusted association in both sexes. Scored naively the drop is 0.097
AUC and reads as post-pandemic degradation. Scoring the *same* reduced model on
both periods separates it: **0.053 is the missing questionnaire** (0.793 →
0.740) and **0.043 is the period** (0.740 → 0.696) — but that interval is
[0.000, 0.088], and a defensible alternative crosswalk moves it to [−0.010,
0.077]. So no change in discrimination is claimed. What did change is
prevalence: **8.4% → 12.2%**.

**4 · The explorer scores without the API, and that is proved rather than
asserted.** The served model exports to 19 KB of JSON per sex, so the What-if
page scores instantly and keeps working while a free-tier API wakes — or if it
never does. A reimplementation can drift silently, so 460 profiles are scored
both ways and compared: **max disagreement 1.1e-16**, machine epsilon. Flipping
the sigmoid sign, ignoring `drop="if_binary"` or imputing with the mean instead
of the median each fail the build; all three were applied to confirm it.

## What this project demonstrates

| | |
|---|---|
| **Survey methodology** | Design-based variance (Taylor linearization on PSU/strata, design effect 2.6), weights applied to estimation *and* model fitting, weighted CV and metrics throughout |
| **Data integrity** | Caught and documented an NHANES file-overlap trap that silently double-counts 5,569 respondents |
| **Honest evaluation** | One shared split across all models, bootstrap CIs on every metric, DeLong tests, a temporal holdout against an unseen survey wave, and a 2021–23 transport test that separates the cost of a redesigned questionnaire from real change — then declines to claim the change |
| **Sensitivity analysis** | E-values quantifying how strong unmeasured confounding would need to be, and multiple imputation showing the results survive the dropped respondents |
| **Treatment access** | Prescription records linked to symptom status, showing who with elevated symptoms actually receives treatment |
| **Communicating uncertainty** | Factors ranked by effect size *with their fragility attached*, so the associations that would collapse under weak confounding are as visible as the ones that hold. Every served prediction carries a design-based interval from the same replicate machinery |
| **Decision science** | Thresholds tuned on out-of-fold predictions for a stated screening objective, not left at 0.5 |
| **Explainability** | SHAP global importance plus per-prediction local attributions served through the API |
| **Fairness** | Subgroup performance across 34 strata, measured **at the cut-off the model actually ships** — which exposed a 0.46 sensitivity gap by income that threshold-free metrics had hidden, and showed the previously published calibration gradient to be largely a Brier artifact |
| **Engineering** | Typed FastAPI + React app, Docker image, CI with lint/coverage/pipeline smoke tests, a hashed `make` DAG that rebuilds only what an edit invalidated, and a browser-side port of the served model proved equal to scikit-learn to 1e-16 |

<p align="center">
  <img src="docs/images/findings.png" alt="Findings page: forest plot of adjusted odds ratios by sex, prevalence curves for sleep and income, and the threshold comparison" width="88%">
</p>

<p align="center">
  <img src="docs/images/models.png" alt="Models page: ROC-AUC with bootstrap intervals, DeLong comparisons, and sensitivity at the default versus tuned threshold" width="44%">
  <img src="docs/images/predict.png" alt="Predict page: an explained individual prediction with SHAP contributions" width="44%">
</p>

<p align="center">
  <em>Findings, model comparison and an explained prediction. Regenerate with
  <code>npm run screenshots</code>.</em>
</p>

## Try it locally

```bash
docker build -t healthspan-api .   # after running the pipeline once
docker run -p 8000:8000 healthspan-api
curl localhost:8000/api/ready
```

## Pipeline

```
NHANES .XPT (public) -> raw/ -> validate -> interim/ -> clean/harmonise
  -> merge on SEQN -> processed/analytical_dataset.parquet
  -> EDA + weighted statistics -> models (LR / RF / LightGBM)
  -> calibration + SHAP -> model cards
  -> FastAPI backend -> React + TypeScript + Tailwind frontend
```

## Key results

All figures are survey-weighted and computed on a single shared train/test
split, so pooled and sex-specific models are directly comparable.

**Population**

- Weighted prevalence of elevated depressive symptoms: **7.8%** (CI 7.34–8.23);
  women **9.8%** vs men **5.7%**.
- Being told by a doctor you have trouble sleeping is the strongest adjusted
  association in both sexes (**women OR 3.46, men OR 5.34**), and the most
  robust — it would take an unmeasured confounder of RR 2.9 to explain away.
- **Being uninsured** carries higher odds even after adjusting for income and
  education (OR 1.20 women / 1.37 men), so this is access, not just poverty.
- **62.5% of adults with elevated symptoms report no antidepressant**, and
  coverage runs opposite to burden: 43.8% of insured against **15.4% of
  uninsured**, and 44.3% of Non-Hispanic White adults against 21.5% of
  Mexican American adults. The groups with the highest prevalence have the
  lowest treatment rates.
- The associations that would collapse under *weak* confounding — sitting
  time, BMI, physical activity — are close to what everyday health advice
  emphasises most. That is not evidence they do not matter; it is evidence
  this data cannot establish that they do.
- Income is the next-strongest driver (adjusted OR per PIR unit: 0.85 women /
  0.83 men) — prevalence is several times higher below the poverty line.
- Each extra chronic condition: adjusted OR 1.23 (women) / 1.34 (men).
- Sleep is **U-shaped** in both sexes (linear term < 1, quadratic term > 1;
  adjusted p = 2.1e-8 women / 5.8e-7 men for the linear term, 1.2e-6 / 1.4e-7
  for the quadratic) — a supporting factor, not the strongest.
- Any physical activity is protective in both sexes (adjusted OR 0.69 women /
  0.74 men).

**Models** (survey-weighted, shared held-out test set, n = 7,439)

| Model | ROC-AUC [95% CI] | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression | 0.816 [0.792–0.840] | 0.313 | 0.062 |
| Random forest | 0.818 [0.793–0.841] | 0.317 | 0.063 |
| LightGBM | 0.816 [0.792–0.840] | 0.313 | 0.062 |

- **No pair of models is statistically distinguishable** (DeLong, all p > 0.05).
  Logistic regression and LightGBM only part in the fourth decimal (ROC-AUC
  0.8159 vs 0.8164, Brier 0.06172 vs 0.06173), which is why their rows read the
  same. The AUC ordering sits inside the noise, which is why the deployed model is the
  simplest and most interpretable of the three rather than the nominal top scorer.
- **Threshold matters more than model choice.** At the default 0.5 cut-off these
  models recover ~8% of cases and the random forest predicts almost no positives
  at all. Thresholds selected on out-of-fold training predictions for an 80%
  sensitivity screening target reach **0.79–0.81 sensitivity** on test, at a PPV
  of ~0.17.
- **Temporal validation**: trained on 2005–2016 and tested on the unseen
  2017–March 2020 wave, ROC-AUC falls to **0.786–0.794** (a drop of 0.023–0.030).
  These are the honest deployment numbers; the random-split figures are
  optimistic.
- **Sex is modelled separately**: calibrated logistic per sex — women ROC-AUC
  **0.808**, men **0.805** — with the regularisation strength, the calibration
  method *and the screening cut-off* selected per sex against the *calibrated*
  estimator, which is what actually ships. The API dispatches on the profile's
  sex and scores it against that sex's cut-off (women 0.077 → 0.78 sensitivity,
  men 0.044 → 0.81). A single pooled cut-off does not transfer: the calibrated
  probabilities sit on different scales per sex, so the shared 0.056 overshoots
  the target for women — flagging about half of them (0.89 sensitivity) — and
  just misses it for men (0.80).
- **Transport to 2021–2023, with the two effects separated.** The
  post-pandemic cycle redesigned its sleep and activity questionnaires, so 10 of
  the model's 36 features do not exist in it — including `told_trouble_sleeping`,
  the strongest adjusted association in both sexes. Scoring a model that *can*
  run on 2021–23 against that cycle alone gives a 0.097 AUC drop, which reads as
  post-pandemic degradation and would be wrong. Scoring the same reduced model
  on both periods splits it: **0.053 is the cost of the missing questionnaire**
  (0.793 → 0.740 on the 2017–2020 holdout) and **0.043 is the change between
  periods** (0.740 → 0.696), with a 95% interval of [0.000, 0.088] that touches
  zero — and the sleep crosswalk, which is an instrument assumption rather than a
  fact, moves it to [−0.010, 0.077]. So no change in discrimination is claimed.
  What did change is prevalence: **8.4% → 12.2%** between the two periods.
- Hyperparameters come from an Optuna search logged to MLflow. The gains were
  marginal (≤0.007 CV AUC), which is itself the finding: this problem is limited
  by the signal in self-reported survey data, not by model capacity.

> **Data-integrity note.** The 2017–2018 two-year file is deliberately excluded.
> The 2017–March 2020 pre-pandemic file already covers that period and re-issues
> the same respondents under new SEQNs, so including both double-counts every
> 2017–2018 respondent and inflates the pooled weight denominator to 17.2 years
> instead of the correct 15.2. Earlier versions of this project made that
> mistake; the headline numbers moved slightly when it was fixed, but no
> conclusion reversed.

Full details: `reports/research_report/eda_statistics_findings.md` and
`reports/model_cards/model_cards.md`.

## Getting started

### 1. Environment

Python ≥ 3.11. Install the project itself, not just its dependencies: the
`healthspan-*` stage commands below are console scripts declared in
`pyproject.toml`, and `requirements.txt` alone does not put them on PATH.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"   # console scripts + test/lint/tuning tools
```

### 2. Rebuild everything, or just what went stale

```bash
make -n all     # print the dependency graph without running it
make all        # rebuild only what is out of date
make check      # lint + backend tests + frontend tests + build
```

The pipeline is a DAG of real file targets, so editing one config or module
rebuilds exactly the stages downstream of it rather than all fifteen. Staleness
is by timestamp, so a comment-only edit still marks its outputs out of date —
conservative by design; `make -n all` shows what an edit invalidated before you
spend the time. The full build needs the ~300 MB NHANES download, so it is a
local target; CI runs `make check`.

The individual stages, if you would rather drive them yourself:

### 2b. Build the data (optional — artefacts already generated)

```bash
healthspan-build          # download + validate + clean + merge all cycles
healthspan-eda            # weighted EDA tables and charts
healthspan-stats          # design-based prevalence, ORs, interactions, E-values
healthspan-sensitivity    # multiple imputation vs complete case
healthspan-treatment-gap  # who with elevated symptoms receives treatment
```

### 3. Train and evaluate

```bash
healthspan-train       # LR / RF / LightGBM, CV + shared stratified split
healthspan-evaluate    # metric table + ROC/PR/calibration plots
healthspan-calibrate   # isotonic calibration
healthspan-sex-models  # sex-specific calibrated models (deployed)
healthspan-explain     # SHAP global + local
healthspan-fairness    # subgroup performance
healthspan-temporal    # train 2005-2016, test on the unseen 2017-2020 wave
healthspan-intervals   # Rao-Wu replicate refits behind the prediction interval
healthspan-transport   # 2021-23 transport: feature loss vs period change
healthspan-export-web  # model weights + parity fixtures for browser scoring
healthspan-model-card  # regenerate the model card from the artifacts
```

Optional hyperparameter search (Optuna, tracked in MLflow):

```bash
python -m src.models.tune   # writes artifacts/models/tuned_params.json
mlflow ui --backend-store-uri sqlite:///artifacts/mlruns/mlflow.db
```

Each is also runnable as `python -m src.models.<name>`.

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
pytest tests -q -p no:warnings --cov=src --cov=app
npm run build          # type-check + production build (app/frontend, Node 22)
```

`tests/test_pipeline_smoke.py` runs the real train -> threshold -> evaluate path
on a synthetic fixture, so CI validates the modelling code without needing the
NHANES download.

## Project layout

- `src/data` — download, validate, clean, merge (raw → processed parquet).
- `src/features` — no-leakage feature engineering (PA MET-minutes, conditions).
- `src/analysis` — EDA, design-based survey variance, statistics, E-values and
  multiple imputation.
- `src/models` — shared split, training, tuning, calibration, thresholds,
  uncertainty (bootstrap + DeLong), temporal validation, SHAP, fairness.
- `app/backend` — FastAPI API (dataset, explorer, predict, explain, content).
- `app/frontend` — React + TS + Tailwind SPA (7 pages; three legacy routes redirect).
- `configs/` — pipeline + variable definitions (cycle gating, recodes,
  cross-cycle reference files).
- `docs/` — [implementation plan](docs/implementation_plan.md), [dataset selection](docs/dataset_selection.md), [ethics](docs/ethics.md), [60-second demo](docs/demo.md).
- `reports/` — figures, model cards, research report.
- `notebooks/` — narrative EDA notebook (executed, with outputs).
- `artifacts/` — trained models, metrics, SHAP, MLflow runs (git-ignored).

## Deployment

The API ships as a Docker image with the trained models baked in — the served
estimator is two calibrated logistic pipelines totalling ~416 KB, so the tree
ensembles are excluded from the image via `.dockerignore`.

- Backend: `docker build -t healthspan-api .` then any container host; a Render
  blueprint is included (`render.yaml`).
- Frontend: Vercel (`app/frontend/vercel.json`), as a **static demo with no API**
  (`npm run build:static`). Every page except What-if only reads, so
  `make static-data` asks the live API for each of its 12 read responses and writes
  them to `app/frontend/public/data/` (~150 KB, ~38 KB gzipped); the static build
  reads those files instead of `/api/...`. They are committed because Vercel has no
  data to regenerate them from. CI runs `python -m app.backend.static_export
  --check`, which fails if the code behind those responses changed since the export,
  and the export refuses to write anything but aggregates: no respondent IDs, no
  per-person arrays, no filesystem paths, and no estimate or weighted total for a
  cell under 80 respondents. To point the full app at a hosted API instead, build
  with `npm run build` and set `VITE_API_BASE` to the API URL.
- CI: GitHub Actions — `ruff` + `pytest` with a 45% coverage floor, Vitest + the
  frontend build, a Docker image that must boot and serve, and a check that the build
  context ships every file the API reads.
- **The explorer scores profiles without the API.** The deployed estimator is
  two calibrated logistic regressions, and the arithmetic behind a prediction is
  a standardise, a one-hot, a dot product and a sigmoid — so the weights are
  exported to 19 KB of JSON per sex (`healthspan-export-web`) and the What-if
  page scores locally and instantly. On a free host that sleeps, the number
  appears immediately while the API wakes; if it never wakes, the page keeps the
  number and says plainly that the SHAP explanation, percentile and interval are
  unavailable. The API remains the reference implementation.

  This is a reimplementation, so it is tested as one: `healthspan-export-web`
  writes 400 held-out profiles and 60 whole profiles with the probabilities
  scikit-learn gives them, and the frontend suite re-scores every one in
  TypeScript. Max disagreement **1.1e-16** — machine epsilon. Flipping the
  sigmoid sign, dropping the `if_binary` one-hot rule or imputing with the mean
  instead of the median all fail the build.
- Hosting: the static demo is live at
  [healthspan-ai-demo.vercel.app](https://healthspan-ai-demo.vercel.app) (Vercel
  project `healthspan-ai-demo`, built from `app/frontend` with `npm run build:static`).
  It carries the model and the exported responses, so it needs no API. The API
  itself is not hosted yet: the image and Render blueprint are ready, but no
  service exists. What only the API can give is the What-if page's SHAP
  explanation, population percentile, screening cut-off and design-based
  interval; the static demo shows the browser-scored probability and says so.

`GET /api/ready` reports which artifacts are present, so a deployment missing its
models returns an actionable 503 rather than a stack trace.

## Limitations

- Cross-sectional, self-reported NHANES data — associations, not causation.
- Standard errors are design-based two ways: Taylor linearization on the
  PSU/strata design (regression errors clustered on the PSU) and a Rao–Wu
  rescaled bootstrap over 200 replicate samples of the PSUs. The two agree to
  within 5.3% on the headline prevalence (SE 0.224 vs 0.212, CI 7.34–8.23 vs
  7.37–8.20), which is the point of computing both. The design effect of ~2.6
  means naive intervals would be about 26% too narrow; the replicate estimate
  decomposes it into 1.86 from unequal weighting and 1.25 from clustering. The
  grouped Explorer and findings tables still report naive weighted intervals
  (no PSU/strata adjustment), so those subset CIs are slightly too narrow.
- PHQ-9 ≥ 10 indicates elevated symptoms, not a clinical diagnosis.
- Class imbalance (8.9% positive) caps PR-AUC and PPV at any useful sensitivity.
- **Detection depends on income.** At the deployed cut-off, sensitivity for
  women runs from 0.92 (CI 0.86–0.96) below the poverty line to 0.45
  (0.27–0.68) at PIR ≥ 4.0, and the share flagged from 68% to 16%. The
  intervals do not overlap. No single threshold removes this; equalising
  sensitivity requires unequal cut-offs and a higher flag rate in the
  under-detected groups. Calibration-in-the-large is close to flat across income
  for women (O/E 0.98–1.12); the one real miscalibration is men below the
  poverty line (O/E 1.23). An earlier version of this README reported a
  calibration gradient from Brier scores — Brier is bounded by the base rate, so
  that gradient was largely prevalence. See
  [model card](reports/model_cards/model_cards.md) and [ethics](docs/ethics.md).
- Discrimination degrades by 0.02–0.03 AUC against an unseen later wave, so the
  random-split metrics overstate real deployment performance.

## Sources

- NHANES 2005–2023 public data, CDC/NCHS (models trained on 2005–2020).
- Kroenke K, Spitzer RL, Williams JB. The PHQ-9. *J Gen Intern Med.* 2001;16(9):606–613.

## License

MIT License for the code — see [LICENSE](LICENSE). NHANES data is public domain and not covered by it — see [DATA_LICENSE.md](DATA_LICENSE.md).
