# Model Cards — HealthSpan AI

*Generated from artifacts on 2026-09-10 by `healthspan-model-card`. Do not edit by hand.*

Research/education only. These models estimate the *likelihood* of elevated
depressive symptoms (PHQ-9 ≥ 10) from self-reported survey data. They are not
clinical tools and never output a diagnosis. See [ethics](../../docs/ethics.md).

## Data

- Pooled NHANES 2005-2006, 2007-2008, 2009-2010, 2011-2012, 2013-2014, 2015-2016, 2017-2020 (7 analytic cycles), adults 20+, complete PHQ-9 outcome.
- The 2017–2018 two-year file is **excluded**: the 2017–March 2020
  pre-pandemic file already covers that period and re-issues the same
  respondents under new SEQNs, so including both double-counts them
  (NCHS guidance; pooled denominator is 15.2 years, not 17.2).
- Analytic sample: **37,191** respondents (3,312 elevated, 8.9% unweighted / 7.8% survey-weighted).
- 36 input features; no target leakage (PHQ-9 items, weights and survey-design columns excluded).
- Shared canonical split (random): 29,752 train / 7,439 test.
  Every model — pooled and sex-specific — is fitted and scored on this
  same partition, so all metrics below are directly comparable.
- **Fitting is survey-weighted** (pooled MEC weights as `sample_weight`);
  metrics are weighted to the same scale.

## Performance (shared held-out test set)

Ranking metrics with 95% percentile-bootstrap intervals:

| Model | ROC-AUC [95% CI] | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression | 0.820 [0.795–0.843] | 0.317 | 0.0615 |
| Random forest | 0.819 [0.794–0.841] | 0.316 | 0.0625 |
| LightGBM | 0.822 [0.799–0.844] | 0.315 | 0.0614 |

### Are the models actually distinguishable?

DeLong's test for correlated ROC curves, on the same held-out rows:

| Comparison | ΔAUC | p | Verdict |
|---|---|---|---|
| logistic vs random_forest | +0.0079 | 0.054 | **not** distinguishable |
| logistic vs lightgbm | +0.0039 | 0.359 | **not** distinguishable |
| random_forest vs lightgbm | -0.0040 | 0.188 | **not** distinguishable |

No pair separates at the 5% level. The AUC ordering is inside the noise,
which is the substantive justification for deploying the simplest and
most interpretable of the three rather than the nominal top scorer.

## Operating point

Prevalence is ~9%, so the default 0.5 cut-off is not neutral — it is
extremely conservative. Thresholds are therefore selected on
**out-of-fold training predictions** (never the test set) to hit a
screening target of 80% sensitivity.

| Model | Threshold | Sensitivity | Specificity | PPV | Flagged | Sens. @ 0.5 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.0582 | 0.809 | 0.671 | 0.172 | 0.366 | 0.093 |
| Random forest | 0.0752 | 0.801 | 0.679 | 0.173 | 0.359 | 0.000 |
| LightGBM | 0.0516 | 0.808 | 0.662 | 0.167 | 0.375 | 0.057 |

The final column is why this matters: at 0.5 these models recover almost
no cases, and the random forest is essentially a constant classifier.
Low PPV at the screening point is the accepted cost of high sensitivity —
appropriate for flagging a conversation, not for making a decision.

## Temporal validation

Fitted on 2005-2006, 2007-2008, 2009-2010, 2011-2012, 2013-2014, 2015-2016 (n=29,303); 
tested on 2017-2020 (n=7,888), a period
the model never saw. This is a stricter test than the random split,
which lets respondents from the same cycle sit on both sides.

| Model | Temporal ROC-AUC [95% CI] | Random-split ROC-AUC | Drop |
|---|---|---|---|
| Logistic regression | 0.793 [0.769–0.818] | 0.820 | +0.026 |
| Random forest | 0.795 [0.771–0.818] | 0.819 | +0.023 |
| LightGBM | 0.788 [0.764–0.812] | 0.822 | +0.033 |

Discrimination degrades by roughly 0.02–0.03 AUC against a future wave.
The random-split figures are therefore optimistic as an estimate of
real-world deployment performance, and the temporal numbers are the
honest ones to quote.

## Deployed model: sex-specific logistic regression

Women and men are modelled as **separate populations** — prevalence and
several associations differ materially. The API dispatches to the model
matching the profile's sex. Both are fitted on their slice of the shared
split, so these numbers are comparable with the pooled table above.

| Model | n | Test rows | ROC-AUC | PR-AUC | Brier | Calibration |
|---|---|---|---|---|---|---|
| Female | 18,954 | 3,833 | 0.813 | 0.352 | 0.0769 | sigmoid |
| Male | 18,237 | 3,606 | 0.807 | 0.263 | 0.0442 | sigmoid |

Calibration method is **selected empirically per sex** on held-out Brier
score rather than fixed in advance; isotonic and sigmoid are both fitted
and the better one kept. They do not agree across sexes, which is why
the choice is made rather than assumed.

### Screening cut-off

Each sex is scored against a cut-off tuned on its **own** out-of-fold
training predictions for the 80% sensitivity target. A single pooled
cut-off does not transfer here: the calibrated probabilities sit on
different scales per sex, so one shared number overshoots the target
for women — flagging over half of them — and undershoots it for men.

| Model | Threshold | Sensitivity | Specificity | PPV | Flagged |
|---|---|---|---|---|---|
| Female | 0.0774 | 0.796 | 0.673 | 0.214 | 0.374 |
| Male | 0.0434 | 0.829 | 0.654 | 0.117 | 0.371 |

### Calibration (pooled models)

| Model | ROC-AUC | Brier |
|---|---|---|
| Logistic regression | 0.804 | 0.0698 |
| Random forest | 0.812 | 0.0694 |
| LightGBM | 0.820 | 0.0682 |

## Fairness

Subgroup performance is measured across 34 strata (sex, age band, race/ethnicity, education, income) and published in
`artifacts/models/fairness_report.csv`.

Calibration remains weakest for low-income and less-educated
respondents — the groups with the highest prevalence. A tool least
reliable where burden is greatest is a real harm, and is the primary
reason this project refuses individual-level use.

## Limitations

- Cross-sectional and self-reported: associations, not causal effects.
- Standard errors are weighted approximations, not fully PSU/strata-adjusted.
- PHQ-9 ≥ 10 indicates elevated symptoms, not a clinical diagnosis.
- Class imbalance caps PR-AUC and PPV at any useful sensitivity.
- Findings describe US adults 2005–March 2020 and should not be
  transported to other countries or to the present without re-estimation.

