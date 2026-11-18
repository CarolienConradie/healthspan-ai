"""Static research, methodology and ethics content served by the API."""

RESEARCH_FIGURES = [
    {
        "file": "sleep_vs_phq.png",
        "title": "Sleep and elevated depressive symptoms, by sex",
        "caption": (
            "Prevalence of PHQ-9 >= 10 by usual hours of sleep, shown separately for "
            "women and men. The U-shape holds in both sexes: women <6h 15.4%, 7-8h 6.6%, "
            ">=9h 15.3%; men <6h 7.6%, 7-8h 4.3%, >=9h 11.5%. The trough sits at 7-8 "
            "hours in both, and women exceed men at every sleep duration. Bars show "
            "weighted prevalence with 95% CIs."
        ),
    },
    {
        "file": "pa_vs_phq.png",
        "title": "Physical activity and elevated depressive symptoms, by sex",
        "caption": (
            "Prevalence by physical-activity domain (GPAQ), separately for women and "
            "men. Meeting the activity threshold in each domain is associated with lower "
            "prevalence in both sexes. Any activity (any of five GPAQ domains): women "
            "8.9% vs 13.9% inactive; men 5.3% vs 9.6% inactive (respondents who did not "
            "complete the activity block are excluded). The gap is largest for the "
            "recreation domains."
        ),
    },
    {
        "file": "lifestyle_vs_phq.png",
        "title": "Smoking, drinking and elevated depressive symptoms, by sex",
        "caption": (
            "Smoking shows a strong dose-like gradient in both sexes: daily smokers "
            "21.3% (women) and 11.6% (men) vs never-smokers 7.5% and 4.5%. Drinking is "
            "J-shaped in both: never 14.1% / 7.9%, daily 7.4% / 4.5%, 1-2x/yr 15.1% / "
            "9.1% (women / men)."
        ),
    },
    {
        "file": "demographics_vs_phq.png",
        "title": "Demographics and elevated depressive symptoms, by sex",
        "caption": (
            "Prevalence by age, education and income, separately for women and men. "
            "Both sexes peak in middle age (women 11.2% at 50-59, men 7.0%) and are "
            "lowest at 70-80 (7.0% / 4.5%). Education and income gradients are steep in "
            "both: <9th grade 16.5% (women) / 9.8% (men) vs college+ 4.7% / 2.9%; income "
            "<1.0 20.0% / 12.1% vs >=4.0 5.2% / 2.9%. Women exceed men at every level."
        ),
    },
    {
        "file": "health_vs_phq.png",
        "title": "Health conditions and elevated depressive symptoms, by sex",
        "caption": (
            "Prevalence by BMI, diabetes and number of chronic conditions, separately "
            "for women and men. The condition-count gradient is the strongest in both "
            "sexes: 0 conditions 6.1% (women) / 4.1% (men), rising steeply with each "
            "additional condition. BMI (obese II+ 13.9% / 8.1% vs normal 7.0% / 7.1%) "
            "and diabetes (16.5% / 9.0% vs no 9.0% / 5.4%) also show clear gradients."
        ),
    },
    {
        "file": "phq_prevalence_by_cycle.png",
        "title": "Prevalence by survey cycle, by sex",
        "caption": (
            "Weighted prevalence across the analytic 2005 to March 2020 cycles, separately for "
            "women and men. Women's prevalence (6.5-11.5%) exceeds men's (4.3-6.8%) in "
            "every cycle, with no clear trend in either sex. The 2021-2023 cycle is "
            "shown in the Explorer as a reference-only surface."
        ),
    },
    {
        "file": "weighted_age_sex.png",
        "title": "Prevalence by age and sex",
        "caption": (
            "Weighted prevalence by age group, shown separately for women and men. The "
            "female curve sits above the male curve at every age, and both rise to a "
            "peak around ages 50-59 (women 11.2%, men 7.0%) before declining. Shaded "
            "bands are 95% CIs."
        ),
    },
    {
        "file": "missingness_heatmap.png",
        "title": "Missingness by cycle",
        "caption": (
            "Fraction of respondents missing each variable in each cycle; 1.0 means the "
            "variable was not collected in that cycle. This visualises why some features "
            "(e.g. sleep items) are only defined in certain cycles."
        ),
    },
]

RESEARCH = {
    "headline": (
        "Across US adults (NHANES 2005 to March 2020), 7.8% report elevated depressive "
        "symptoms (PHQ-9 >= 10): 9.8% of women vs 5.7% of men. The strongest "
        "association in both sexes is being told by a doctor that you have trouble "
        "sleeping (women OR 3.46, men OR 5.34), followed by income and the number "
        "of chronic conditions. Sleep duration is also U-shaped - both short (<6h) "
        "and very long (>=9h) sleep carry a higher likelihood than the 7-8 hour "
        "trough - but it is one of several factors rather than the strongest."
    ),
    # Narrative points only. Every numeric finding is computed from the
    # analysis artifacts and served by /api/findings — hard-coded figures here
    # drifted silently the last time the models were re-estimated.
    "key_findings": [
        "Women exceed men in every age, income, education and sleep group.",
        "A doctor-told sleep complaint is the strongest adjusted association in "
        "both sexes, and is notably stronger in men.",
        "Sleep duration is U-shaped: both short and very long sleep carry higher "
        "prevalence than the 7-8 hour trough.",
        "The socioeconomic gradient (income and education) is steeper than any "
        "behavioural factor measured.",
        "Not currently smoking is the second-strongest adjusted association in "
        "women, ahead of physical activity and sleep duration.",
        "The sleep x sex interaction is not statistically significant (p = 0.17), "
        "so separate models for women and men are a modelling choice based on "
        "different prevalence and association strengths, not a proven interaction.",
    ],
    "limitations": [
        "Cross-sectional NHANES data: associations are not causal.",
        "Self-reported sleep, activity, smoking and conditions.",
        "The grouped Explorer and findings tables report naive weighted confidence "
        "intervals (no PSU/strata adjustment), so they are slightly too narrow; "
        "regressions and the headline estimate are design-adjusted.",
        "PHQ-9 >= 10 indicates elevated symptoms, not a clinical diagnosis.",
    ],
    "figures": RESEARCH_FIGURES,
}

METHODOLOGY = {
    "data": (
        "Pooled NHANES 2005 to March 2020 (7 analytic cycles: D-I plus the "
        "2017-March 2020 pre-pandemic file), US adults 20+. 43,412 respondents; "
        "37,191 with a complete PHQ-9 score. Two files are carried as "
        "dataset-only reference surfaces and never enter an estimate: the "
        "2017-2018 two-year file, because the pre-pandemic file already covers "
        "that period and re-issues those respondents under new SEQNs (pooling "
        "both would double-count them), and the 2021-2023 cycle, whose "
        "redesigned sleep and physical-activity items are not comparable with "
        "earlier cycles."
    ),
    "target": (
        "Elevated depressive symptoms = PHQ-9 total >= 10 (Kroenke et al. 2001), "
        "computed from all 9 items (DPQ010-DPQ090) with complete responses only."
    ),
    "features": (
        "36 features: demographics, socioeconomic position (poverty ratio, "
        "education, marital status), sleep (hours, trouble sleeping, snoring, "
        "daytime sleepiness), physical activity (GPAQ MET-minutes/week), smoking, "
        "alcohol, BMI, blood pressure, and 13 chronic conditions. No target leakage."
    ),
    # Deliberately free of specific metrics: the numbers move whenever anything
    # is re-estimated, and the Models and Findings pages compute them live from
    # the artifacts. Figures written here drifted twice before.
    "models": (
        "Logistic regression, random forest and LightGBM, all fitted on one "
        "shared train/test split so their results are directly comparable, with "
        "5-fold cross-validation inside the training half only. None of the "
        "three is statistically distinguishable from the others, so the deployed "
        "model is the simplest and most interpretable: a separate calibrated "
        "logistic regression for women and men, with both the regularisation "
        "strength and the calibration method chosen per sex against the "
        "calibrated estimator. Current figures are on the Models page."
    ),
    "explainability": (
        "SHAP: TreeExplainer for LightGBM, LinearExplainer for logistic. The API "
        "returns per-feature log-odds contributions for each synthetic profile."
    ),
    "fairness": (
        "Subgroup performance reported by sex, age, education and income; all "
        "subgroups exceed interpretability thresholds. Calibration is worse for "
        "low-income and less-educated groups (see model card)."
    ),
}

ETHICS = {
    "disclaimer": (
        "HealthSpan AI is a research and education tool. It estimates the "
        "population-level likelihood of elevated depressive symptoms from "
        "self-reported survey data. It does not diagnose, screen, or provide "
        "medical advice, and it should never be used for treatment, insurance, "
        "or employment decisions."
    ),
    "privacy": (
        "NHANES is public data released by the CDC/NCHS. All records are "
        "de-identified; no personal data is stored by this application."
    ),
    "individual_use": (
        "The what-if page runs the model on profiles you build, but it is a "
        "demonstration of the model's mechanism, not an assessment of a person. "
        "At the screening cut-off the model flags roughly 366 people per 1,000 "
        "to find 63 with elevated symptoms, so five of every six flagged do "
        "not have them. It reports where a profile sits relative to survey "
        "respondents rather than issuing a verdict, and it is not a test."
    ),
    "harms": (
        "Models reflect population averages and may be less accurate for "
        "individuals or for groups with small samples. Calibration quality varies "
        "by subgroup (see fairness section). Any individual concerned about their "
        "mental health should speak to a qualified health professional."
    ),
    "sources": [
        "Kroenke K, Spitzer RL, Williams JB. The PHQ-9. J Gen Intern Med. 2001;16(9):606-613.",
        "NHANES 2005-2023 public data, CDC/NCHS (models trained on 2005-2020).",
        "NHANES Analytic Guidelines for weighted, pooled estimates.",
    ],
}


# Illustrative profiles for the Predict page. These are *synthetic* population
# archetypes assembled from NHANES marginal distributions, not real respondents
# and not case studies. They exist so a visitor can see an explained prediction
# in one click instead of filling in twenty fields, and they are chosen to span
# the risk range the model actually produces.
PERSONAS = [
    {
        "id": "rested",
        "label": "Well-rested professional",
        "summary": "45, sleeps 7-8h, active, no sleep complaint, comfortable income.",
        "profile": {
            "age_years": 45,
            "sex": "Female",
            "education": "College graduate or above",
            "marital_status": "Married",
            "poverty_income_ratio": 4.5,
            "sleep_hours": 7.5,
            "told_trouble_sleeping": "No",
            "daytime_sleepiness": "Rarely (1x/month)",
            "sedentary_minutes": 300,
            "bmi": 24.0,
            "waist_circumference": 82.0,
            "systolic_bp": 115.0,
            "diastolic_bp": 72.0,
            "pa_moderate_recreation_days": 4,
            "pa_moderate_recreation_minutes": 45,
        },
    },
    {
        "id": "short_sleeper",
        "label": "Short sleeper under strain",
        "summary": "38, sleeps under 6h, diagnosed sleep trouble, sedentary, low income.",
        "profile": {
            "age_years": 38,
            "sex": "Female",
            "education": "High school graduate/GED",
            "marital_status": "Divorced",
            "poverty_income_ratio": 0.8,
            "sleep_hours": 5.0,
            "told_trouble_sleeping": "Yes",
            "daytime_sleepiness": "Often (5-15x/month)",
            "sedentary_minutes": 660,
            "bmi": 32.5,
            "waist_circumference": 105.0,
            "systolic_bp": 128.0,
            "diastolic_bp": 84.0,
            "conditions": ["asthma", "arthritis"],
        },
    },
    {
        "id": "older_active",
        "label": "Older active retiree",
        "summary": "68, sleeps 8h, walks daily, several chronic conditions, mid income.",
        "profile": {
            "age_years": 68,
            "sex": "Male",
            "education": "Some college or AA degree",
            "marital_status": "Married",
            "poverty_income_ratio": 2.6,
            "sleep_hours": 8.0,
            "told_trouble_sleeping": "No",
            "daytime_sleepiness": "Sometimes (2-4x/month)",
            "sedentary_minutes": 420,
            "bmi": 27.5,
            "waist_circumference": 99.0,
            "systolic_bp": 134.0,
            "diastolic_bp": 76.0,
            "conditions": ["arthritis", "coronary_heart_disease"],
            "pa_walk_bicycle_days": 6,
            "pa_walk_bicycle_minutes": 40,
        },
    },
]
