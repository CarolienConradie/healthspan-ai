# HealthSpan AI — Dataset Selection Document

## 1. Purpose

Document the source datasets, variable domains, harmonisation rules and exclusions for the HealthSpan AI research question:

> Can sleep, physical activity, sedentary behaviour, lifestyle, demographic, socioeconomic and health factors predict elevated depressive symptoms in a large population dataset — and which factors are most strongly associated?

## 2. Source: NHANES (National Health and Nutrition Examination Survey)

- **Owner:** CDC / National Center for Health Statistics (NCHS)
- **License/access:** Public domain; free, no registration for public-release `.XPT` files
- **Structure:** Biennial cross-sectional cycles. Each participant has a respondent sequence number (`SEQN`) linking all files.
- **Design notes:** Complex, multistage, probability-sampled survey. Masked variance units (`SDMVPSU`, `SDMVSTRA`) and 2-year exam weights (`WTMEC2YR`) are provided for variance and prevalence estimation.

## 3. Cycles Selected

**2007–2008 through 2017–2018 (6 cycles).**

| Cycle | File suffix | DEMO year | Rationale |
|---|---|---|---|
| 2007–2008 | `_E` | 2007 | Earliest cycle with current PAQ (GPAQ-based) and DPQ structure |
| 2009–2010 | `_F` | 2009 | Consistent variable set |
| 2011–2012 | `_G` | 2011 | Consistent; RIDRETH3 (NH Asian) added but RIDRETH1 remains comparable |
| 2013–2014 | `_H` | 2013 | Consistent |
| 2015–2016 | `_I` | 2015 | Consistent |
| 2017–2018 | `_J` | 2017 | Latest full standard cycle before BPX variable renaming (2019+) |

**Excluded:**
- 1999–2006: PAQ used a different instrument (no `PAQ605–PAD680`).
- 2019–2020 (P_) prepandemic release: `BPX*` renamed to `BPXOS*`, sedentary/PA variable changes, different sample frame; would require a separate harmonisation track.

## 4. Files per Cycle

| Domain | File | Key variables |
|---|---|---|
| Demographics | `DEMO` | `SEQN`, `SDDSRVYR`, `RIAGENDR`, `RIDAGEYR`, `RIDRETH1`, `DMDEDUC2`, `DMDMARTL`, `INDFMPIR`, `WTMEC2YR`, `SDMVPSU`, `SDMVSTRA` |
| Mental wellbeing | `DPQ` | `DPQ010`–`DPQ090` (PHQ-9) |
| Sleep | `SLQ` | 2007–2016: `SLD010H`; 2017–2018: `SLD012`, `SLD013`, `SLQ030`, `SLQ040`, `SLQ050`, `SLQ120` |
| Physical activity | `PAQ` | `PAQ605`–`PAD680` (GPAQ) |
| Smoking | `SMQ` | `SMQ040` |
| Alcohol | `ALQ` | `ALQ101`, `ALQ120`, `ALQ130` |
| Diabetes | `DIQ` | `DIQ010` |
| Medical conditions | `MCQ` | `MCQ010`, `MCQ160A–N`, `MCQ220` |
| Body measures | `BMX` | `BMXBMI`, `BMXWAIST` |
| Blood pressure | `BPX` | `BPXSY1`–`3`, `BPXDI1`–`3` |

## 5. Target Definition (documented, verified)

- **Instrument:** Patient Health Questionnaire-9 (PHQ-9), NHANES `DPQ` module. Items ask how often the respondent was bothered by each of nine symptoms over the past two weeks.
- **Item coding:** 0 = Not at all; 1 = Several days; 2 = More than half the days; 3 = Nearly every day.
- **Total score:** sum of `DPQ010`–`DPQ090` (range 0–27). Per NHANES DPQ analytic notes, the total is computed **only for persons with complete responses to all nine items**.
- **Threshold:** total **≥ 10** → "elevated depressive symptoms" (yes/no). Source: Kroenke K, Spitzer RL, Williams JBW. *The PHQ-9: validity of a brief depression severity measure.* J Gen Intern Med 2001;16:606–13 (a score ≥10 has 88% sensitivity and 88% specificity for major depression).
- **Interpretation:** We label this outcome "elevated depressive symptoms" (a screening-derived, population-level indicator). It is **not** a clinical diagnosis of depression.
- **Missing rules:** any non-missing item (7/9/refused/unknown) invalidates the score → participant excluded from the target (no imputation of the outcome).
- **Cohort:** adults aged 20+ (aligns with `DMDEDUC2`/`DMDMARTL` availability and the 18+ DPQ public file).

## 6. Harmonisation Rules

| Domain | Rule |
|---|---|
| Sleep duration | `SLD010H` (2007–2016) / `SLD012` (2017–2018). Both are weekday/workday-framed. 2017–2018 codes 2 and 14 recoded to 2.0 and 14.0. |
| Physical activity | Identity mapping of `PAQ605`–`PAD680` across cycles. Derived `total_met_minutes_week` per GPAQ: `8×(PAD615×PAQ610) + 4×(PAD630×PAQ625) + 4×(PAD645×PAQ640) + 8×(PAD660×PAQ655) + 4×(PAD675×PAQ670)`. |
| Sedentary | `PAD680` (minutes/day) across cycles. |
| Education | `DMDEDUC2` 5 categories, consistent 2007–2018 (20+). |
| Income | `INDFMPIR` (ratio, capped at 5.0) + `INDFMIN2` (annual family income band) as cross-checks. |
| Chronic conditions | Consistent letter mapping confirmed in `MCQ_E` and `MCQ_J`: asthma `MCQ010`, arthritis `MCQ160A/a`, CHF `B/b`, CHD `C/c`, angina `D/d`, MI `E/e`, stroke `F/f`, emphysema `G/g`, chronic bronchitis `K/k`, liver `L/l`, thyroid `M/m`, gout `N/n`, cancer `MCQ220`. `chronic_condition_count` = count of "yes" responses. |
| Blood pressure | Mean of available `BPXSY1-3` / `BPXDI1-3`. |
| BMI | `BMXBMI` direct. Categories per WHO/NIH cut-points (documented in methodology). |
| Weights | `WTMEC2YR`. Pooled 6-cycle weights = `WTMEC2YR / 6` (NHANES Analytic Guidelines for multi-cycle combining). |

## 7. Missing-Data Strategy

1. Document missingness per variable and cycle (pipeline emits a missingness report).
2. Target: complete-case requirement (all 9 PHQ-9 items).
3. Exposures: models use the maximal available complete-case subset for the chosen feature set; no cross-cycle imputation of the target or of key exposures without explicit justification.
4. Missingness is analysed as a potential source of bias (ethics/limitations documentation).

## 8. Leakage Audit

- The outcome derives solely from `DPQ010–090`. No sleep/PA/BMI/lifestyle variable is used in target construction.
- `DPQ030` ("trouble falling/staying asleep") is **excluded** from features — it is part of the PHQ-9 score itself (outcome leakage).
- Interactions are computed from exposure features only, inside the split, and fitted within training folds.

## 9. Reproduction

- `scripts/download_data.sh` or `python -m src.data.download` fetches all files with retries; a manifest (URLs, dates, sha256) is written to `data/raw/manifest.json`.
- Nothing is committed to git except code, config, tests, docs and small example outputs; raw/interim/processed data are git-ignored (`.gitignore`).
