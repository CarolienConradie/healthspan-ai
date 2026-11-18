# EDA & Statistics Findings: Elevated Depressive Symptoms (PHQ-9 ≥ 10)

**Research/education only.** This document reports population-level associations in
pooled NHANES data spanning 2005 to March 2020 (seven analytic cycles). The 2017-2018
and 2021-2023 files are carried as dataset-only reference surfaces in the Explorer and
never enter an estimate: the 2017-March 2020 pre-pandemic file already covers the
2017-2018 period under new SEQNs, so using both would double-count those respondents.
It is not medical advice and does not diagnose anyone.
**Women and men are analysed and reported as separate populations throughout.**

## Analytic sample

- Respondents: 43,412 US adults aged 20+ (7 analytic cycles, 2005-2006 to the
  2017-March 2020 pre-pandemic file).
- Valid PHQ-9 outcome (complete score): 37,191; elevated (score ≥ 10): 3,312 (8.9% unweighted).
- All estimates below are weighted with the pooled sample weight (WTMEC2YR scaled by
  cycle duration / 15.2 years; WTMECPRP for the 2017-2020 pre-pandemic file).

## Prevalence

- Overall weighted prevalence of elevated depressive symptoms: **7.8%** (95% CI 7.34-8.23).
- By sex: female **9.8%**, male **5.7%** — women exceed men by ~4 percentage points.
- By age (peak): women 11.2% at 40-59 (lowest 6.7% at 70-80); men 7.2% at 50-59
  (lowest 4.0% at 70-80).
- By income (poverty_income_ratio): women <1.0 → 20.0%, ≥4.0 → 5.1%; men <1.0 → 12.0%, ≥4.0 → 2.7%.
- By education: women <9th grade 16.5%, college graduate or above 4.8%;
  men 9.8% and 2.6% respectively.

![Prevalence by survey cycle, by sex](../figures/phq_prevalence_by_cycle.png)

**What this shows:** in every analytic cycle, women's weighted prevalence
(6.5-11.5%) sits above men's (4.3-6.8%), and neither sex shows a clear time trend.
Bars are weighted prevalence with 95% CIs.

![Prevalence by demographics, by sex](../figures/demographics_vs_phq.png)

**What this shows:** the gradients hold within each sex. Both peak in middle age
(50-59) and are lowest at 70-80. Education and income show a steep inverse gradient in
both sexes, and women exceed men at every age, education and income level.

## Sleep (main exposure of interest)

U-shaped gradient by usual hours of sleep:

| Sleep hours | Women | Men |
|---|---|---|
| <6h | **15.4%** | **7.6%** |
| 6-7h | 7.3% | 4.2% |
| 7-8h | **6.4%** | **4.3%** |
| 8-9h | 8.3% | 7.0% |
| ≥9h | **15.4%** | **11.9%** |

- Told by a doctor they have trouble sleeping: women **19.7%** vs 5.2% no;
  men **14.6%** vs 2.9% no.
- Daytime sleepiness "almost always": women 32.1% vs men 24.5% ("never" 3.5% / 2.8%).
- Snort/stop breathing frequently (5+ nights/week): women 27.8% vs men 13.0% ("never" 7.7% / 4.4%).

![Sleep and elevated depressive symptoms, by sex](../figures/sleep_vs_phq.png)

**What this shows:** the U-shape is present in both sexes. Women: <6h 15.4% and ≥9h
15.4% vs 6.4% at 7-8h. Men: <6h 7.6% and ≥9h 11.9% vs 4.3% at 7-8h. The trough sits at
the commonly recommended 7-8 hours for both, and women exceed men at every sleep duration.

## Physical activity, lifestyle, health

- Any active (any of the five GPAQ domains - vigorous/moderate work, vigorous/moderate
  recreation, or walking/bicycling): women active 8.9% vs inactive 13.9%; men active
  5.3% vs inactive 9.6%. Non-respondents to the activity block are excluded rather than
  counted as inactive.
- Smoking: daily vs never — women 21.3% vs 7.5%; men 11.6% vs 4.5%.
- Conditions (0 vs 5+): women 6.1% → 27-39%; men 4.1% → 16-34%.
- Diabetes: women yes 16.5% vs no 9.0%; men yes 9.0% vs no 5.4%.
- BMI (obese II+ vs normal): women 13.9% vs 7.0%; men 8.1% vs 7.1%.
- Drinking (never / daily / 1-2x/yr): women 14.1% / 7.4% / 15.1%; men 7.9% / 4.5% / 9.1%.

![Physical activity and elevated depressive symptoms, by sex](../figures/pa_vs_phq.png)

**What this shows:** meeting the activity threshold is associated with lower prevalence
in every GPAQ domain and in both sexes — the inactive bars sit above the active bars
throughout. The gap is largest for the recreation domains.

![Lifestyle: smoking and drinking, by sex](../figures/lifestyle_vs_phq.png)

**What this shows:** smoking has a strong dose-like gradient in both sexes (daily smokers
~2.6-2.8x never-smokers). Drinking is J-shaped rather than linear in both sexes — daily
drinkers look like the lowest prevalence group while never-drinkers and infrequent
drinkers (1-2x/yr) are highest, complicating any simple interpretation.

![Health conditions and elevated depressive symptoms, by sex](../figures/health_vs_phq.png)

**What this shows:** the number of chronic conditions is the strongest health gradient in
both sexes — prevalence climbs from 6.1% (women) / 4.1% (men) with none to roughly
20-40% with five or more. BMI and diabetes also show clear gradients. These are
cross-sectional correlations (poor health and depression co-occur); they are not causal.

## Prevalence by age and sex

![Prevalence by age and sex](../figures/weighted_age_sex.png)

**What this shows:** the female curve sits above the male curve at every age. Both sexes
peak in middle age (around 50-59; women 11.2%, men 7.0%) and decline afterwards. The
age shape is the reason the analytic models include a quadratic age term.

## Missingness by cycle

![Missingness heatmap](../figures/missingness_heatmap.png)

**What this shows:** 1.0 means a variable was not collected in that cycle, so several
features (e.g. the sleep items) are only defined in specific cycles. This is why the
models use complete-case outcomes and why cycle gating matters — pooling only makes
sense for features that exist across the analytic cycles.

## Univariate associations (weighted logistic, OR with 95% CI)

By sex (separate univariate models):

| Predictor | Women OR | Women 95% CI | Men OR | Men 95% CI |
|---|---|---|---|---|
| Trouble sleeping (yes vs no) | 4.49 | 4.06-4.97 | 5.83 | 5.11-6.64 |
| Sleep hours (per hour) | 0.833 | 0.810-0.857 | 0.886 | 0.853-0.921 |
| Physical activity (any active) | 0.603 | 0.546-0.665 | 0.526 | 0.457-0.604 |
| Smoking not at all (vs daily) | 0.300 | 0.271-0.332 | 0.356 | 0.314-0.404 |
| Education college+ (vs 9-11th) | 0.250 | 0.212-0.295 | 0.303 | 0.245-0.375 |
| Poverty ratio (per unit) | 0.740 | 0.719-0.763 | 0.748 | 0.721-0.776 |
| Condition count (per condition) | 1.380 | 1.341-1.421 | 1.407 | 1.358-1.458 |

Respondents who did not complete the physical-activity block (all five GPAQ
domains missing, ~10% of the analytic sample) are excluded from the PA model
rather than treated as inactive; the physical-activity ORs are therefore
computed on the ~90% who answered it. Generated by `python -m src.analysis.run_stats`
(`reports/eda/univariate_ors_by_sex.csv`).

## Adjusted models (fit separately by sex)

Because prevalence and several associations differ, the adjusted model is fit
separately for women and men (same 25-parameter predictor set, sex term removed).

| Predictor | Women | Men |
|---|---|---|
| Told trouble sleeping | **3.46** (3.00-3.99) | **5.34** (4.43-6.44) |
| Any physical activity | **0.69** (0.61-0.79) | **0.74** (0.62-0.89) |
| Sleep hours (per hour) | 0.54 (0.47-0.63) | 0.61 (0.53-0.71) |
| Condition count (per condition) | 1.23 (1.17-1.29) | 1.33 (1.26-1.41) |
| Poverty income ratio (per unit) | 0.85 (0.82-0.88) | 0.83 (0.78-0.88) |

- **Trouble sleeping is the strongest adjusted association in both sexes**, and is
  notably stronger in men (5.34 vs 3.46).
- Sleep remains U-shaped in both sexes (the quadratic term is significant in both).
- Physical activity is similarly protective in both sexes (0.69 vs 0.74).
- The deployed ML model therefore fits and dispatches to a separate model per sex.

## Interactions (separate models, one interaction each)

| Test | Term | OR | p |
|---|---|---|---|
| Sleep x sex | male: sleep_hours | 1.065 | 0.167 |
| PA x sex | male: any-active | 0.870 | 0.213 |
| Sleep x PA | sleep_hours: any-active | 1.047 | 0.258 |

None of the three interaction tests reaches conventional significance (smallest
p = 0.17), so they do not justify separate models on statistical grounds. The
stratified models are a modelling choice made because prevalence and marginal
associations differ between women and men.

## Limitations

- Regression standard errors are clustered on the PSU within stratum (the svyglm-style
  first-order correction), and the headline prevalence uses design-based Taylor variance.
  The grouped prevalence tables (Explorer and findings) still report naive weighted
  confidence intervals — no PSU/strata adjustment — so those subset CIs are slightly
  too narrow.
- Cross-sectional: associations are not causal; reverse causation (e.g., depression
  worsening sleep) is possible.
- Self-reported sleep/PA/sedentary/smoking; trouble-sleeping question asks about
  doctor-told history and may correlate with healthcare access.
- 2017-2020 pre-pandemic file uses WTMECPRP weights and covers 3.2 years; its 2017-2018
  subset overlaps the J cycle release.
- The 2021-2023 cycle (in the Explorer) is not comparable: its sleep and physical-activity
  items were redesigned and some conditions items were dropped, so it is excluded here.
- PHQ-9 screening indicates likelihood of elevated symptoms, not a clinical diagnosis.
- Multiple comparisons across dozens of univariate predictors inflate type I error.
- ~10% of the analytic sample did not complete the physical-activity block; those
  respondents are excluded from PA-grouped prevalence and from any model term using
  `pa_any_active` (previously they were silently treated as inactive).

## Files

- `reports/eda/prevalence_table.csv` - all weighted prevalence breakdowns above.
- `reports/eda/univariate_ors.csv` - pooled univariate OR table (column `term`).
- `reports/eda/univariate_ors_by_sex.csv` - univariate OR table fit separately per sex.
- `reports/eda/adjusted_model.csv` - pooled adjusted model ORs/CIs/p-values.
- `reports/eda/adjusted_model_female.csv` / `adjusted_model_male.csv` - sex-stratified adjusted models.
- `reports/eda/interactions.csv` - interaction tests.
- `reports/eda/eda_summary.json` - headline prevalence numbers.
- `reports/figures/*.png` - 8 EDA charts, each embedded above with a "What this shows" note.
  All findings charts are rendered as Female / Male panels: `phq_prevalence_by_cycle`,
  `demographics_vs_phq`, `sleep_vs_phq`, `pa_vs_phq`, `lifestyle_vs_phq`,
  `health_vs_phq`, `weighted_age_sex`, `missingness_heatmap`.
