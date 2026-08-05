# Model Cards — HealthSpan AI (v1)

Research/education only. These models estimate the *likelihood* of elevated
depressive symptoms (PHQ-9 ≥ 10) from self-reported survey data. They are not
clinical tools and never output a diagnosis.

## Data

- Pooled NHANES 2005-2020 (8 cycles, including the 2017-March 2020 pre-pandemic
  file), adults 20+, complete PHQ-9 outcome.
- Analytic sample: **42,016** respondents (3,749 elevated, 8.9% unweighted).
- 36 input features (12 continuous, 14 binary, 10 categorical; encoded one-hot).
- Train/test split: 80/20 stratified; 5-fold CV inside train only.
- No target leakage: PHQ-9 items, weights, and survey-design columns excluded.
- Class imbalance left as-is (no resampling); probability output is calibrated.

## Performance (held-out test, n = 8,404)

| Model | ROC-AUC | PR-AUC | Precision* | Recall* | F1* | Balanced acc* | Brier |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.800 | 0.314 | 0.504 | 0.079 | 0.136 | 0.536 | 0.0707 |
| Random forest | 0.803 | 0.325 | 0.000 | 0.000 | 0.000 | 0.500 | 0.0713 |
| LightGBM | **0.812** | **0.348** | 0.557 | 0.104 | 0.175 | 0.548 | **0.0689** |

\* at the fixed 0.5 threshold. Random forest predicts no positives at 0.5
(conservative probabilities under class imbalance); it is competitive on
rank-based metrics (AUC).

- 5-fold CV ROC-AUC (train split): logistic 0.809, random forest 0.811, LightGBM 0.819.
- Calibrated (isotonic, cross-fit on train) Brier: logistic 0.0706, random forest 0.0703, LightGBM 0.0687.
- Baseline: predicting the 8.9% prevalence for everyone gives Brier ≈ 0.081, so all
  models improve on the trivial classifier.

## Deployed model: sex-specific Logistic Regression

Females and males are treated as **separate populations**: a dedicated logistic
regression is fit and calibrated for each sex (prevalence 9.8% vs 5.8% and
several associations differ materially; the sleep x sex interaction is
significant, p=0.011). The API dispatches to the model matching the profile's
sex, so the same input yields different, sex-appropriate probabilities.

| Sex | n (train+test) | Positives | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|
| Female | 21,420 | 2,367 | 0.813 | 0.358 | 0.083 |
| Male | 20,596 | 1,382 | 0.790 | 0.239 | 0.057 |

Sex-stratified adjusted associations (weighted logistic, OR):

| Predictor | Female | Male |
|---|---|---|
| Any physical activity | **0.71** | **0.74** |
| Told trouble sleeping | 3.51 | **5.28** |
| Sleep hours (per hour) | 0.56 | 0.64 |
| Condition count (per condition) | 1.24 | 1.31 |
| Poverty income ratio (per unit) | 0.85 | 0.81 |

Physical activity is similarly protective in both sexes; a doctor-told trouble
sleeping history is more strongly associated with elevated symptoms in men.

### Top global features (mean |SHAP|, test set)

1. Told by doctor you have trouble sleeping (yes) — 0.532
2. Poverty income ratio — 0.365
3. Sex (male) — 0.214
4. Age — 0.207
5. Sleep hours — 0.170
6. Marital status (married) — 0.161
7. Condition count — 0.144
8. Education (college graduate) — 0.105
9. Daytime sleepiness (rarely) — 0.100
10. BMI — 0.096

Consistent with the weighted statistics phase: sleep complaints, socioeconomic
position, sex, comorbidity burden, and physical activity dominate. All inputs are
self-reported and associations are cross-sectional.

## Calibration

Isotonic calibration (CalibratedClassifierCV, 5-fold cross-fit on train) applied
to the deployed model. Predicted probabilities can be read as likelihoods, but
they are **not** prevalence-adjusted disease risk and should not be treated as
clinical probabilities.

## Intended use

- Exploratory research and science communication on modifiable lifestyle factors.
- Interactive "what-if" exploration of a synthetic profile's estimated likelihood
  of elevated depressive symptoms.
- Not for screening, diagnosis, treatment decisions, insurance, or employment use.

## Limitations

- Cross-sectional NHANES data — associations are not causal.
- Self-reported sleep, activity, smoking, and conditions; recall/social-desirability bias.
- Survey weights used for descriptive statistics, not for model fitting (models are
  unweighted; rank metrics are robust to this for prediction).
- No PSU/strata cluster adjustment in model fitting.
- Rare-class: 8.9% prevalence; PR-AUC is low even though ROC-AUC is solid.
- PHQ-9 ≥ 10 indicates elevated symptoms, not a clinical depression diagnosis.

## Fairness / subgroup performance (held-out test)

All subgroups exceed the interpretability thresholds (n ≥ 100, ≥ 20 positives), so
no subgroup was dropped. ROC-AUC varies modestly across groups (0.73-0.83); the model
discriminates best for 50-59 year-olds (0.830) and worst for 70-80 year-olds (0.751).

Calibration is systematically **worse for disadvantaged groups** (higher Brier):

| Group | Value | Brier | ROC-AUC |
|---|---|---|---|
| Income | < 1.0 (below poverty line) | **0.120** | 0.752 |
| Income | ≥ 4.0 | 0.037 | 0.768 |
| Education | Less than 9th grade | **0.098** | 0.795 |
| Education | College graduate | 0.036 | 0.731 |
| Sex | Female | 0.083 | 0.800 |
| Sex | Male | 0.058 | 0.787 |

Probabilities are less reliable for lower-income and less-educated respondents —
an important fairness caveat when interpreting individual predictions.

## Artifacts

- `artifacts/models/{logistic,random_forest,lightgbm}.joblib` — raw pipelines (pooled).
- `artifacts/models/{logistic_female,logistic_male}*.joblib` — sex-specific raw +
  calibrated pipelines (deployed).
- `artifacts/models/*_calibrated.joblib` — isotonic-calibrated pipelines.
- `artifacts/models/metrics.csv`, `metrics.json`, `train_summary.json`,
  `calibrated_metrics.json`, `sex_models_metrics.json`.
- `reports/eda/adjusted_model_{female,male}.csv` — sex-stratified adjusted ORs.
- `artifacts/explainability/global_importance.json`, `local_lightgbm.json`.
- `reports/figures/roc_curves.png`, `pr_curves.png`, `calibration_curves.png`, `shap_summary_lightgbm.png`, `confusion_*.png`.
