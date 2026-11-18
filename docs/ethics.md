# Ethics, limitations and responsible use

HealthSpan AI models the association between sleep, physical activity,
socioeconomic position, chronic conditions and **elevated depressive symptoms**
(PHQ-9 ≥ 10) in a large public health survey. Mental health is a sensitive
domain and survey data carries real limits, so this document states plainly
what the project does, what it must not be used for, and where it can cause
harm.

## 1. Intended use

**In scope.** Research, teaching and methods demonstration: exploring
population-level associations in NHANES, illustrating an end-to-end explainable
ML workflow, and showing how survey design, calibration and fairness analysis
change the conclusions you are allowed to draw.

**Out of scope.** Any individual-level decision. Specifically, the model must
not be used for clinical diagnosis or screening, treatment or referral
decisions, insurance underwriting or pricing, employment or admissions
screening, or any other consequential decision about a person.

The application never outputs a diagnosis. The what-if page runs the model on
profiles the visitor constructs, and is deliberately framed as a demonstration
of the model's mechanism rather than an assessment: it leads with which factors
moved the output and where the profile sits among survey respondents, not with
a personal verdict. At the screening cut-off the model flags roughly 366 people
per 1,000 to find 63 with elevated symptoms — five of every six flagged do not
have them, which is why it is presented as an illustration and not a test.

## 2. What the outcome actually measures

The target is a PHQ-9 total score of 10 or higher on a **self-administered
questionnaire**, recorded at a single point in time. This indicates *elevated
depressive symptoms*, which is not the same thing as a clinical diagnosis of
major depressive disorder — that requires a clinician, a longer window of
observation, and functional-impairment criteria the survey does not capture.

Self-report also introduces differential measurement: stigma around mental
health varies by culture, sex, age and setting, so under-reporting is unlikely
to be uniform across the subgroups the model compares.

## 3. Causality

NHANES is **cross-sectional**. Exposure and outcome are measured at the same
visit, so the direction of every relationship in this project is unidentified.
Short sleep may contribute to depressive symptoms; depressive symptoms
famously disrupt sleep; and both may be driven by pain, shift work, caregiving
load or poverty. The reported odds ratios are adjusted associations, not
effects. No claim in this repository should be read as "X causes Y", and the
reports are written to avoid causal language.

## 4. Sex-stratified modelling

Prevalence and associations differ materially between women and men, while the
sleep × sex interaction is not statistically significant (p = 0.17). Separate
models are therefore a modelling choice for subgroup accuracy and
interpretability, not evidence of a demonstrated interaction; the API dispatches
on the profile's sex.

This is a modelling choice with an ethical cost, and it is worth being explicit
about it. Stratifying improves accuracy for both groups and avoids a pooled
model that fits the majority pattern and quietly underperforms for one sex. It
also means the system treats sex as a hard input with no option to decline, and
it encodes a binary that does not describe every respondent — NHANES itself
records only male/female, so the project inherits that limitation and cannot
say anything about non-binary or transgender people. Nothing here should be
extrapolated to them.

Race and ethnicity are included as adjustment variables because excluding them
would misattribute the effects of structural inequity to other covariates. They
are **not** interpreted as biological causes; observed differences reflect
racism, access to care, and socioeconomic position, not innate risk.

## 5. Fairness and subgroup performance

Subgroup performance is measured and published rather than assumed
(`src/models/fairness.py`, `reports/model_cards/model_cards.md`).

**A correction to an earlier version of this section.** This document used to
state that "calibration is measurably worse for low-income and less-educated
respondents". That claim rested on the Brier score, and it does not survive a
better metric. Brier is bounded by the base rate, so a perfectly calibrated
model still scores a high-prevalence subgroup worse; ranking subgroups by Brier
largely recovers the prevalence ordering. Measured by calibration-in-the-large
(observed/expected, which is prevalence-invariant), calibration is close to flat
across income for women — O/E 0.98 to 1.12 with no trend, against a Brier score
that falls monotonically from 0.132 to 0.041 over the same rows. The real
miscalibration is narrower than advertised: men below the poverty line, whose
burden the model under-predicts by about a quarter (O/E 1.23).

**The larger equity fact is about the cut-off, not the calibration.** This model
ships a screening threshold, and a single threshold applied to a calibrated score
necessarily flags more of a high-prevalence group. At the deployed cut-off,
sensitivity for women runs from 0.92 (95% CI 0.86–0.96) below the poverty line
down to 0.45 (0.27–0.68) at PIR ≥ 4.0, while the share flagged falls from 68% to
16%. The intervals do not overlap, so this is a real gap. Measuring fairness only
with ROC-AUC and Brier — both threshold-free — made the largest disparity in the
system invisible.

This gap cannot be removed by picking a different single threshold: equalising
sensitivity requires *unequal* cut-offs, which raises the flag rate and lowers
PPV in the currently under-detected groups. That is the calibration versus
equal-opportunity trade-off, and it is stated here rather than resolved
silently. A tool whose detection rate depends this strongly on income is not one
to point at an individual, which remains the main reason this project refuses
individual-level use.

Subgroups with small samples carry wide, sometimes uninformative intervals.
Where a subgroup is too small to support an estimate, that is reported rather
than smoothed over: three of the 34 strata are flagged on that basis and are
excluded from the gap comparison above.

## 6. Privacy

NHANES public-release files are de-identified by NCHS before publication. The
application stores no user input: profiles submitted to `/api/predict` are held
in memory for the duration of the request, are not logged, and are not
persisted. No account, cookie or identifier is required to use the demo.

Attempting to re-identify NHANES respondents violates the NCHS data use
agreement and is prohibited.

## 7. Survey design

NHANES uses a complex, oversampled, multi-stage probability design. Estimates
that ignore the sampling weights are biased toward oversampled groups.
Descriptive statistics in this project are weighted; the headline prevalence
uses design-based Taylor variance (design effect ~2.6) and regression standard
errors cluster on the PSU within stratum. The grouped Explorer and findings
tables still report naive weighted confidence intervals (no PSU/strata
adjustment), so those subset intervals are slightly too narrow. This is stated
alongside every interval rather than left implicit.

Replicate-weight variance — previously listed here as not implemented — is now
available as a Rao–Wu rescaled bootstrap over the PSUs
(`src/models/replicates.py`). It serves two purposes. It is an independent check
on the Taylor estimate, and the two agree to within 5.3% on the headline
prevalence, which is the only reason either should be trusted. And it supplies
the uncertainty attached to every prediction the API serves.

That prediction interval describes the **model**, not the person. It answers
"how much would this estimate move had the survey sampled different
communities", which is a question about sampling. It does not answer "how
uncertain is this individual's outcome", which is far wider and which this
project does not attempt to quantify for anyone. The API returns that
distinction as text alongside the bounds, and the interface shows it, precisely
because a bare range invites the second reading.

## 8. Known limitations

- Cross-sectional design — associations only, no causal identification.
- Self-reported exposures and outcome, with non-uniform reporting bias.
- Class imbalance (~8.9% positive) limits precision at any useful recall.
- Complete-case analysis on the outcome; respondents missing PHQ-9 are dropped,
  and missingness is unlikely to be completely at random.
- The 2021–2023 cycle is carried as a dataset-only surface: its sleep and
  physical-activity items were redesigned and are not comparable with earlier
  cycles, so it never enters a model or a prevalence estimate.
- Findings describe US adults from 2005–2020 and should not be transported to
  other countries or to the present day without re-estimation.

## 9. If you are struggling

This project cannot help you, and it is not trying to. If you are worried about
your mental health, please contact a qualified health professional. In a
crisis, contact your local emergency services or a crisis line — in the US,
call or text **988** (Suicide & Crisis Lifeline).

## 10. Sources

- Kroenke K, Spitzer RL, Williams JB. The PHQ-9: validity of a brief depression
  severity measure. *J Gen Intern Med.* 2001;16(9):606–613.
- NHANES 2005–2023 public data, CDC/NCHS (models trained on 2005–2020).
- NHANES Analytic Guidelines for weighted, pooled estimates.
