"""Pydantic request/response schemas for the HealthSpan AI API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CONDITIONS = [
    "asthma",
    "arthritis",
    "congestive_heart_failure",
    "coronary_heart_disease",
    "angina",
    "heart_attack",
    "stroke",
    "emphysema",
    "chronic_bronchitis",
    "liver",
    "thyroid",
    "gout",
    "cancer",
]


# Population defaults, so a caller can submit a partial profile and the API
# fills the rest with a typical NHANES adult rather than rejecting the request.
# Numeric values are medians and categorical values are modes over the analytic
# cycles (2005-2020), captured at authoring time. They must be revisited when
# the dataset or its analytic cycle set changes.
# These are population reference points, NOT a claim about any individual.
DEFAULTS = {
    "age_years": 50.0,
    "sex": "Female",
    "race_ethnicity": "Non-Hispanic White",
    "education": "Some college or AA degree",
    "marital_status": "Married",
    "poverty_income_ratio": 1.8,
    "sleep_hours": 7.0,
    "told_trouble_sleeping": "No",
    "daytime_sleepiness": "Sometimes (2-4x/month)",
    "snoring_frequency": "Frequently (5+ nights/week)",
    "snort_stop_breathing_frequency": "Never",
    "sedentary_minutes": 300.0,
    "smoking_status": "Not at all",
    "drinking_frequency": 3.0,
    "drinks_per_day_when_drinking": 1.0,
    "diabetes_status": "No",
    "bmi": 28.1,
    "waist_circumference": 97.0,
    "systolic_bp": 121.3,
    "diastolic_bp": 70.7,
}


class ProfileInput(BaseModel):
    # Reject unknown keys rather than dropping them. Every field here has a
    # population default, so an ignored key does not surface as a missing
    # value — it silently substitutes the median and returns a confident
    # probability for a profile the caller never described. A renamed form
    # field or a typo would read as a working answer.
    model_config = ConfigDict(extra="forbid")

    age_years: float = Field(default=DEFAULTS["age_years"], ge=20, le=80)
    sex: Literal["Female", "Male"] = DEFAULTS["sex"]
    race_ethnicity: Literal[
        "Mexican American",
        "Other Hispanic",
        "Non-Hispanic White",
        "Non-Hispanic Black",
        "Other Race (incl. Multi-racial)",
    ] = DEFAULTS["race_ethnicity"]
    education: Literal[
        "Less than 9th grade",
        "9-11th grade",
        "High school graduate/GED",
        "Some college or AA degree",
        "College graduate or above",
    ] = DEFAULTS["education"]
    marital_status: Literal[
        "Married",
        "Widowed",
        "Divorced",
        "Separated",
        "Never married",
        "Living with partner",
    ] = DEFAULTS["marital_status"]
    poverty_income_ratio: float = Field(default=DEFAULTS["poverty_income_ratio"], ge=0.0, le=5.01)
    sleep_hours: float = Field(default=DEFAULTS["sleep_hours"], ge=1.0, le=12.0)
    told_trouble_sleeping: Literal["No", "Yes"] = DEFAULTS["told_trouble_sleeping"]
    daytime_sleepiness: Literal[
        "Never",
        "Rarely (1x/month)",
        "Sometimes (2-4x/month)",
        "Often (5-15x/month)",
        "Almost always (16-30x/month)",
    ] = DEFAULTS["daytime_sleepiness"]
    snoring_frequency: Literal[
        "Never",
        "Rarely (1-2 nights/week)",
        "Occasionally (3-4 nights/week)",
        "Frequently (5+ nights/week)",
    ] = DEFAULTS["snoring_frequency"]
    snort_stop_breathing_frequency: Literal[
        "Never",
        "Rarely (1-2 nights/week)",
        "Occasionally (3-4 nights/week)",
        "Frequently (5+ nights/week)",
    ] = DEFAULTS["snort_stop_breathing_frequency"]
    sedentary_minutes: float = Field(default=DEFAULTS["sedentary_minutes"], ge=0.0, le=1200.0)
    smoking_status: Literal["Every day", "Some days", "Not at all"] = DEFAULTS["smoking_status"]
    drinking_frequency: float = Field(default=DEFAULTS["drinking_frequency"], ge=0.0, le=10.0)
    drinks_per_day_when_drinking: float = Field(default=DEFAULTS["drinks_per_day_when_drinking"], ge=0.0, le=30.0)
    diabetes_status: Literal["No", "Yes", "Borderline"] = DEFAULTS["diabetes_status"]
    bmi: float = Field(default=DEFAULTS["bmi"], ge=10.0, le=80.0)
    waist_circumference: float = Field(default=DEFAULTS["waist_circumference"], ge=40.0, le=250.0)
    systolic_bp: float = Field(default=DEFAULTS["systolic_bp"], ge=60.0, le=260.0)
    diastolic_bp: float = Field(default=DEFAULTS["diastolic_bp"], ge=30.0, le=160.0)
    conditions: list[Literal[tuple(CONDITIONS)]] = Field(default_factory=list)
    pa_vigorous_work_days: float = Field(default=0.0, ge=0.0, le=7.0)
    pa_vigorous_work_minutes: float = Field(default=0.0, ge=0.0, le=600.0)
    pa_moderate_work_days: float = Field(default=0.0, ge=0.0, le=7.0)
    pa_moderate_work_minutes: float = Field(default=0.0, ge=0.0, le=600.0)
    pa_walk_bicycle_days: float = Field(default=0.0, ge=0.0, le=7.0)
    pa_walk_bicycle_minutes: float = Field(default=0.0, ge=0.0, le=600.0)
    pa_vigorous_recreation_days: float = Field(default=0.0, ge=0.0, le=7.0)
    pa_vigorous_recreation_minutes: float = Field(default=0.0, ge=0.0, le=600.0)
    pa_moderate_recreation_days: float = Field(default=0.0, ge=0.0, le=7.0)
    pa_moderate_recreation_minutes: float = Field(default=0.0, ge=0.0, le=600.0)


class ExplanationItem(BaseModel):
    feature: str
    value: float | str | None
    contribution: float


class PredictResponse(BaseModel):
    probability: float
    # Design-based uncertainty in the fitted model: how differently this profile
    # would have been scored had NHANES drawn a different sample of PSUs. None
    # when the replicate artifacts are absent, because the probability is still
    # worth serving without them — see app/backend/artifacts.OPTIONAL_FILES.
    #
    # This is *not* an interval for an individual outcome. Two people with
    # identical answers can differ, and that variation dwarfs this. The field
    # names and `interval_meaning` are deliberately explicit so a client cannot
    # render it as a personal risk range without ignoring the label.
    probability_lo: float | None = None
    probability_hi: float | None = None
    interval_method: str | None = None
    interval_replicates: int | None = None
    interval_meaning: str | None = None
    # Which estimator produced the probability: the sex-specific calibrated
    # model, or the pooled model when the per-sex artifact is missing
    # (inference.load_pipeline falls back rather than failing). Kept on the
    # response so a fallback is never silently served as the sex model.
    model_source: Literal["sex", "pooled"]
    predicted_elevated: bool
    explanation: list[ExplanationItem]
    disclaimer: str
    # Population context. A probability alone is not interpretable; these place
    # the profile among the held-out survey respondents of the same sex.
    percentile: float
    population_median: float
    screening_threshold: float
    # The cut-off's cost, from the same sex-specific artifact that set it. The
    # What-if page states what flagging at this threshold would cost; those
    # numbers were hard-coded from the pooled model and silently stopped
    # matching the threshold beside them once the cut-off became per-sex.
    flagged_per_1000: float
    found_per_1000: float
