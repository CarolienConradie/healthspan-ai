# Model Cards — HealthSpan AI

*Generated from the committed artifacts by `healthspan-model-card`. Do not edit by hand.*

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
| Logistic regression | 0.816 [0.792–0.840] | 0.313 | 0.0617 |
| Random forest | 0.818 [0.793–0.841] | 0.317 | 0.0627 |
| LightGBM | 0.816 [0.792–0.840] | 0.313 | 0.0617 |

### Are the models actually distinguishable?

DeLong's test for correlated ROC curves, on the same held-out rows:

| Comparison | ΔAUC | p | Verdict |
|---|---|---|---|
| logistic vs random_forest | +0.0034 | 0.427 | **not** distinguishable |
| logistic vs lightgbm | +0.0017 | 0.740 | **not** distinguishable |
| random_forest vs lightgbm | -0.0017 | 0.687 | **not** distinguishable |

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
| Logistic regression | 0.0561 | 0.808 | 0.659 | 0.166 | 0.377 | 0.084 |
| Random forest | 0.0736 | 0.801 | 0.675 | 0.172 | 0.362 | 0.001 |
| LightGBM | 0.0424 | 0.793 | 0.647 | 0.159 | 0.387 | 0.079 |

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
| Logistic regression | 0.793 [0.769–0.818] | 0.816 | +0.023 |
| Random forest | 0.794 [0.770–0.817] | 0.818 | +0.024 |
| LightGBM | 0.786 [0.763–0.811] | 0.816 | +0.030 |

Discrimination degrades by roughly 0.02–0.03 AUC against a future wave.
The random-split figures are therefore optimistic as an estimate of
real-world deployment performance, and the temporal numbers are the
honest ones to quote.

### Transport to 2021–2023

The post-pandemic cycle redesigned its sleep and physical-activity
questionnaires, so 10 of the model's
36 features do not exist in it — including
`told_trouble_sleeping`, the strongest adjusted association in both
sexes. A model that can be scored on 2021–2023 is therefore a weaker
model, and running it against that cycle alone measures two things at
once. Scoring the *same* reduced model on both periods separates them:

| | ROC-AUC [95% CI] | n | Prevalence |
|---|---|---|---|
| Full model, 2017–2020 | 0.793 [0.769–0.818] | 7,888 | 8.4% |
| Reduced model, 2017–2020 | 0.740 [0.702–0.773] | 7,888 | 8.4% |
| Reduced model, 2021–2023 | 0.696 [0.668–0.724] | 5,210 | 12.2% |

- Cost of losing those features: **+0.053** AUC.
- Change between periods: **+0.043** [+0.000, +0.088].

Reported naively, the drop would be +0.097 and would read as
post-pandemic degradation. Most of it is the missing questionnaire.

**Conclusion.** No established change in discrimination on 2021-2023: the interval for the difference touches zero, and the two defensible crosswalk choices do not agree. What did change is prevalence. Weighted prevalence of
elevated symptoms rose from 8.4%
to 12.2% between the two periods.

The sleep crosswalk is an assumption, not a fact: SLD010H asked usual
hours directly, the redesigned SLD012 derives them from bed and wake
times, and the means differ by +0.511 hours (7.083 → 7.594).
Every number above is therefore computed both ways; with the sleep
crosswalk the between-period change is +0.032 [-0.010, +0.077].
The two do not agree on whether there is a change at all, which is
why none is claimed.

## Deployed model: sex-specific logistic regression

Women and men are modelled as **separate populations** — prevalence and
several associations differ materially. The API dispatches to the model
matching the profile's sex. Both are fitted on their slice of the shared
split, so these numbers are comparable with the pooled table above.

| Model | n | Test rows | ROC-AUC | PR-AUC | Brier | Calibration |
|---|---|---|---|---|---|---|
| Female | 18,954 | 3,833 | 0.808 | 0.347 | 0.0773 | sigmoid |
| Male | 18,237 | 3,606 | 0.805 | 0.256 | 0.0443 | sigmoid |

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
| Female | 0.0769 | 0.783 | 0.679 | 0.215 | 0.368 |
| Male | 0.0436 | 0.811 | 0.657 | 0.116 | 0.367 |

### Calibration (pooled models)

| Model | ROC-AUC | Brier |
|---|---|---|
| Logistic regression | 0.816 | 0.0689 |
| Random forest | 0.815 | 0.0692 |
| LightGBM | 0.820 | 0.0684 |

## Fairness

Subgroup performance is measured across 34 strata (sex, age band, education, income) and published in
`artifacts/models/fairness_report.csv`.

3 subgroup(s) too small to interpret (n < 100 or fewer than 20 cases). Their estimates are reported but should not be compared:

- Male / age_group = 70-80 (n=554, 16 cases)
- Male / education = College graduate or above (n=807, 16 cases)
- Male / income_group = 3.0-3.99 (n=402, 17 cases)

### Calibration is not the gradient the Brier score suggests

This report previously ranked subgroups by Brier score and concluded
that calibration was worst for low-income and less-educated
respondents. Brier is bounded by the base rate, so a perfectly
calibrated model still scores a high-prevalence subgroup worse — the
apparent gradient was substantially the prevalence gradient. Measured
by calibration-in-the-large (observed/expected, which is
prevalence-invariant) the picture is different:

| Model | Income (PIR) | n | Brier | O/E | Sens. @ cut-off | Flagged |
|---|---|---|---|---|---|---|
| Female | <1.0 | 743 | 0.132 | 1.11 | 0.92 [0.86–0.96] | 68% |
| Female | 1.0-1.99 | 904 | 0.098 | 1.08 | 0.89 [0.81–0.96] | 52% |
| Female | 2.0-2.99 | 552 | 0.077 | 0.98 | 0.71 [0.53–0.88] | 35% |
| Female | 3.0-3.99 | 390 | 0.056 | 1.12 | 0.72 [0.50–0.92] | 24% |
| Female | >=4.0 | 868 | 0.041 | 0.99 | 0.45 [0.27–0.68] | 16% |
| Male | <1.0 | 610 | 0.102 | 1.23 | 0.92 [0.84–0.98] | 68% |
| Male | 1.0-1.99 | 835 | 0.054 | 0.95 | 0.92 [0.82–0.98] | 52% |
| Male | 2.0-2.99 | 493 | 0.044 | 0.82 | 0.79 [0.58–0.97] | 37% |
| Male | 3.0-3.99 ⚠ | 402 | 0.036 | 0.83 | 0.61 [0.30–0.89] | 30% |
| Male | >=4.0 | 922 | 0.022 | 1.04 | 0.61 [0.32–0.82] | 17% |

Brier falls monotonically with income; O/E does not trend. The
honest statement is that calibration-in-the-large is close to flat
across income for women, and that the real miscalibration is in
men below the poverty line, whose burden the model under-predicts.

### The cost of a single screening cut-off

The model ships one cut-off per sex, and a single cut-off on a
calibrated score necessarily flags more of a high-prevalence group.
That is an equity cost of the operating point, and it is larger than
any difference in ROC-AUC between subgroups:

- Widest spread: **Female/income_group**, 0.46 sensitivity.
- <1.0: sensitivity 0.92 [0.86–0.96], 68% flagged.
- >=4.0: sensitivity 0.45 [0.27–0.68], 16% flagged.

The bootstrap intervals do not overlap, so this is a real gap rather than sampling noise.

Equalising sensitivity across these groups requires *unequal* cut-offs,
which raises the flag rate (and lowers PPV) in the groups currently
under-detected. There is no choice of a single threshold that removes
the gap; this is the calibration/equal-opportunity trade-off, stated
rather than hidden. It is a primary reason this project refuses
individual-level use.

## Limitations

- Cross-sectional and self-reported: associations, not causal effects.
- Regressions cluster on the PSU within stratum and the headline estimate
  uses design-based Taylor variance. The grouped Explorer and findings
  tables still report naive weighted confidence intervals (no PSU/strata
  adjustment), so those intervals are slightly too narrow.
- PHQ-9 ≥ 10 indicates elevated symptoms, not a clinical diagnosis.
- Class imbalance caps PR-AUC and PPV at any useful sensitivity.
- Findings describe US adults 2005–March 2020 and should not be
  transported to other countries or to the present without re-estimation.

