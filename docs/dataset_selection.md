# HealthSpan AI — Dataset Selection Document

## 1. Purpose

Document the source datasets, variable domains, harmonisation rules and exclusions for the HealthSpan AI research question:

> Can sleep, physical activity, sedentary behaviour, lifestyle, demographic, socioeconomic and health factors predict elevated depressive symptoms in a large population dataset — and which factors are most strongly associated?

`configs/pipeline.yaml` and `configs/variables.yaml` are the machine-readable source of truth for everything below; this document explains the reasoning behind them.

## 2. Source: NHANES (National Health and Nutrition Examination Survey)

- **Owner:** CDC / National Center for Health Statistics (NCHS)
- **License/access:** Public domain; free, no registration for public-release `.XPT` files
- **Structure:** Biennial cross-sectional cycles. Each participant has a respondent sequence number (`SEQN`) linking all files.
- **Design notes:** Complex, multistage, probability-sampled survey. Masked variance units (`SDMVPSU`, `SDMVSTRA`) and 2-year exam weights (`WTMEC2YR`) are provided for variance and prevalence estimation.

## 3. Cycles Selected

Nine cycles are downloaded and pooled into the dataset. **Seven are analytic** — they carry every estimate, model and figure — spanning **2005 through March 2020 (15.2 years)**. Two are carried as *dataset-only* reference surfaces: they appear in the Explorer for browsing but are excluded from the pooled weight denominator and from all EDA, statistics and ML.

| Cycle | Suffix | Duration | Role | Rationale |
|---|---|---|---|---|
| 2005–2006 | `_D` | 2.0 y | Analytic | Earliest cycle with the DPQ (PHQ-9) module. **No physical activity** — see below |
| 2007–2008 | `_E` | 2.0 y | Analytic | First cycle with the current GPAQ-based PAQ |
| 2009–2010 | `_F` | 2.0 y | Analytic | Consistent variable set |
| 2011–2012 | `_G` | 2.0 y | Analytic | `RIDRETH3` added but `RIDRETH1` remains comparable |
| 2013–2014 | `_H` | 2.0 y | Analytic | Consistent |
| 2015–2016 | `_I` | 2.0 y | Analytic | Sleep item changes to `SLD012` (see §6) |
| 2017–March 2020 | `P_` | 3.2 y | Analytic | Pre-pandemic release; `WTMECPRP` weights |
| 2017–2018 | `_J` | 2.0 y | **Dataset-only** | Already contained in the pre-pandemic file — see below |
| 2021–2023 | `_L` | 2.0 y | **Dataset-only** | Redesigned sleep and PA instruments |

### The 2017–2018 overlap trap

The 2017–March 2020 pre-pandemic file (`P_` prefix) **already contains the 2017–2018 respondents**, re-issued under new sequence numbers. The SEQN ranges do not overlap (93705–102956 for `_J` against 109266–124822 for `P_`), so nothing in the data itself warns you.

Pooling both silently double-counts every 2017–2018 respondent and inflates the pooled weight denominator to 17.2 years instead of the correct 15.2. NCHS guidance is explicit that the two must not be combined. An earlier version of this project made exactly that mistake; the headline numbers moved slightly when it was fixed, and no conclusion reversed.

`_J` is therefore kept in the dataset for browsing — it is real, published data — but `dataset_only_cycles` in `configs/pipeline.yaml` excludes it from every estimate.

### Physical activity is absent for 2005–2006

The GPAQ-based module (`PAQ605`–`PAD680`) begins in 2007–2008. The 2005–2006 cycle is kept because it carries the PHQ-9 and everything else, but **every physical-activity variable is missing for all 4,979 of its respondents** — 11.5% of the modelling sample.

This is handled as missing, not as zero. `_derive_pa_met_minutes` tracks whether *any* PA indicator was observed for a row and returns `NaN` for `pa_any_active` and `pa_total_met_min` when none was, rather than letting the per-domain `fillna(0.0)` inside the MET sum imply inactivity. Coding an unmeasured cycle as uniformly inactive would have pushed a cycle effect into the physical-activity coefficient.

The consequence differs by consumer, and both are deliberate:

- **Statistics** (adjusted odds ratios, interactions): statsmodels drops incomplete rows, so the published physical-activity estimates are computed on the six cycles that actually measured it.
- **Models**: the imputer inside the fitted pipeline fills `pa_any_active` at the training median, so 2005–2006 rows still contribute their sleep, income, conditions and demographics. The imputer is fitted inside the split, so nothing leaks.

### Other exclusions

- **1999–2004:** the PAQ used a different instrument (no `PAQ605`–`PAD680`), and the DPQ module was not yet fielded.
- **2021–2023 (`_L`):** kept dataset-only. It uses a redesigned sleep questionnaire (Munich ChronoType) and a restructured physical-activity module, so its sleep and PA values are not comparable with the analytic cycles without a separate harmonisation track. It also uses oscillometric blood pressure (`BPXO*`) rather than `BPX*`.

## 4. Files per Cycle

Components restricted to particular cycles are gated by `component_cycles` in `configs/pipeline.yaml` — the pipeline does not attempt to download a file NCHS never published.

| Domain | File | Key variables | Cycles |
|---|---|---|---|
| Demographics | `DEMO` | `SEQN`, `SDDSRVYR`, `RIAGENDR`, `RIDAGEYR`, `RIDRETH1`, `DMDEDUC2`, `DMDMARTL`, `INDFMPIR`, `WTMEC2YR`, `SDMVPSU`, `SDMVSTRA` | all |
| Mental wellbeing | `DPQ` | `DPQ010`–`DPQ090` (PHQ-9) | all |
| Sleep | `SLQ` | `SLD010H` / `SLD012`, `SLQ030`, `SLQ040`, `SLQ050`, `SLQ120` | all |
| Physical activity | `PAQ` | `PAQ605`–`PAD680` (GPAQ) | all |
| Smoking | `SMQ` | `SMQ040` | all |
| Alcohol | `ALQ` | `ALQ101`, `ALQ120`, `ALQ130` | all |
| Diabetes | `DIQ` | `DIQ010` | all |
| Medical conditions | `MCQ` | `MCQ010`, `MCQ160A–N`, `MCQ220` | all |
| Body measures | `BMX` | `BMXBMI`, `BMXWAIST` | all |
| Blood pressure | `BPX` | `BPXSY1`–`3`, `BPXDI1`–`3` | 2005–2018 |
| Blood pressure (oscillometric) | `BPXO` | `BPXOSY1`–`3`, `BPXODI1`–`3` | 2021–2023 |
| Health insurance | `HIQ` | insurance coverage | all |
| Occupation | `OCQ` | labour-force status | all |
| Biochemistry | `BIOPRO`, `HDL`, `GHB` | liver/kidney panel, HDL, HbA1c | all |
| Inflammation | `CRP` | hs-C-reactive protein | 2005–2010 |
| Grip strength | `MGX` | grip dynamometry | 2011–2014 |
| Prescriptions | `RXQ_RX` | prescription medication records | all |

One **cross-cycle reference file** is downloaded once into `data/external/` rather than per cycle: `RXQ_DRUG`, the Multum therapeutic classification mapping a drug ID to its categories (NHANES 1988–2020). It is what lets prescription records be resolved to antidepressant use for the treatment-gap analysis.

Biomarkers, insurance, occupation and grip strength are carried in the pooled dataset for the Explorer and the treatment-gap analysis. They are **not** used as ML features.

## 5. Target Definition (documented, verified)

- **Instrument:** Patient Health Questionnaire-9 (PHQ-9), NHANES `DPQ` module. Items ask how often the respondent was bothered by each of nine symptoms over the past two weeks.
- **Item coding:** 0 = Not at all; 1 = Several days; 2 = More than half the days; 3 = Nearly every day.
- **Total score:** sum of `DPQ010`–`DPQ090` (range 0–27). Per NHANES DPQ analytic notes, the total is computed **only for persons with complete responses to all nine items**.
- **Threshold:** total **≥ 10** → "elevated depressive symptoms" (yes/no). Source: Kroenke K, Spitzer RL, Williams JBW. *The PHQ-9: validity of a brief depression severity measure.* J Gen Intern Med 2001;16:606–13 (a score ≥10 has 88% sensitivity and 88% specificity for major depression).
- **Interpretation:** We label this outcome "elevated depressive symptoms" (a screening-derived, population-level indicator). It is **not** a clinical diagnosis of depression.
- **Missing rules:** any non-missing item (7/9/refused/unknown) invalidates the score → participant excluded from the target (no imputation of the outcome).
- **Cohort:** adults aged 20+ (`ADULT_MIN_AGE` in `src/data/clean.py`; aligns with `DMDEDUC2`/`DMDMARTL` availability and the 18+ DPQ public file).

## 6. Harmonisation Rules

| Domain | Rule |
|---|---|
| Sleep duration | `SLD010H` (2005–2014) / `SLD012` (2015–2016 onward). Both are weekday/workday-framed. Codes 2 and 14 recoded to 2.0 and 14.0. |
| Physical activity | Identity mapping of `PAQ605`–`PAD680` across the analytic cycles. Derived `total_met_minutes_week` per GPAQ: `8×(PAD615×PAQ610) + 4×(PAD630×PAQ625) + 4×(PAD645×PAQ640) + 8×(PAD660×PAQ655) + 4×(PAD675×PAQ670)`. |
| Sedentary | `PAD680` (minutes/day) across cycles. |
| Education | `DMDEDUC2`, 5 categories, consistent across the analytic cycles (20+). |
| Income | `INDFMPIR` (ratio, capped at 5.0) + `INDFMIN2` (annual family income band) as cross-checks. |
| Chronic conditions | Consistent letter mapping confirmed in `MCQ_E` and `MCQ_J`: asthma `MCQ010`, arthritis `MCQ160A/a`, CHF `B/b`, CHD `C/c`, angina `D/d`, MI `E/e`, stroke `F/f`, emphysema `G/g`, chronic bronchitis `K/k`, liver `L/l`, thyroid `M/m`, gout `N/n`, cancer `MCQ220`. `chronic_condition_count` = count of "yes" responses. |
| Blood pressure | Mean of available `BPXSY1-3` / `BPXDI1-3`; `BPXOSY1-3` / `BPXODI1-3` for 2021–2023. Not released for the 2017–March 2020 pre-pandemic file. |
| BMI | `BMXBMI` direct. Categories per WHO/NIH cut-points (documented in methodology). |
| Weights | `WTMEC2YR` scaled by `duration / total_years` for the 2-year cycles; `WTMECPRP × 3.2 / total_years` for the 2017–March 2020 pre-pandemic file (NCHS Series 2 No. 190). `total_years = 15.2`, counting **only** the analytic cycles. Dataset-only cycles carry weights on the same denominator so their units are comparable, without entering any estimate. |

## 7. Missing-Data Strategy

1. Document missingness per variable and cycle (pipeline emits a missingness report).
2. Target: complete-case requirement (all 9 PHQ-9 items).
3. Exposures: models use the maximal available complete-case subset for the chosen feature set; no cross-cycle imputation of the target or of key exposures without explicit justification.
4. Missingness is analysed as a potential source of bias (ethics/limitations documentation), and multiple imputation is run as a sensitivity analysis against the complete-case result (`healthspan-sensitivity`).

## 8. Leakage Audit

- The outcome derives solely from `DPQ010–090`. No sleep/PA/BMI/lifestyle variable is used in target construction.
- `DPQ030` ("trouble falling/staying asleep") is **excluded** from features — it is part of the PHQ-9 score itself (outcome leakage).
- Interactions are computed from exposure features only, inside the split, and fitted within training folds.

## 9. Reproduction

- `healthspan-download` (or `python -m src.data.download`) fetches all files with retries; a manifest (URLs, dates, sha256) is written to `data/raw/manifest.json`. `healthspan-build` runs the full download → validate → clean → merge path.
- The pooled dataset is 56,790 respondents × 66 columns across the nine cycles; the analytic subset (seven cycles) is 43,412 adults aged 20+.
- Nothing is committed to git except code, config, tests, docs and small example outputs; raw/interim/processed data are git-ignored (`.gitignore`).
