"""Pydantic request/response schemas for the HealthSpan AI API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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


class ProfileInput(BaseModel):
    age_years: float = Field(ge=20, le=80)
    sex: Literal["Female", "Male"]
    race_ethnicity: Literal[
        "Mexican American",
        "Other Hispanic",
        "Non-Hispanic White",
        "Non-Hispanic Black",
        "Other Race (incl. Multi-racial)",
    ]
    education: Literal[
        "Less than 9th grade",
        "9-11th grade",
        "High school graduate/GED",
        "Some college or AA degree",
        "College graduate or above",
    ]
    marital_status: Literal[
        "Married",
        "Widowed",
        "Divorced",
        "Separated",
        "Never married",
        "Living with partner",
    ]
    poverty_income_ratio: float = Field(ge=0.0, le=5.01)
    sleep_hours: float = Field(ge=1.0, le=12.0)
    told_trouble_sleeping: Literal["No", "Yes"]
    daytime_sleepiness: Literal[
        "Never",
        "Rarely (1x/month)",
        "Sometimes (2-4x/month)",
        "Often (5-15x/month)",
        "Almost always (16-30x/month)",
    ]
    snoring_frequency: Literal[
        "Never",
        "Rarely (1-2 nights/week)",
        "Occasionally (3-4 nights/week)",
        "Frequently (5+ nights/week)",
    ]
    snort_stop_breathing_frequency: Literal[
        "Never",
        "Rarely (1-2 nights/week)",
        "Occasionally (3-4 nights/week)",
        "Frequently (5+ nights/week)",
    ]
    sedentary_minutes: float = Field(ge=0.0, le=1200.0)
    smoking_status: Literal["Every day", "Some days", "Not at all"]
    drinking_frequency: float = Field(ge=0.0, le=10.0)
    drinks_per_day_when_drinking: float = Field(ge=0.0, le=30.0)
    diabetes_status: Literal["No", "Yes", "Borderline"]
    bmi: float = Field(ge=10.0, le=80.0)
    waist_circumference: float = Field(ge=40.0, le=250.0)
    systolic_bp: float = Field(ge=60.0, le=260.0)
    diastolic_bp: float = Field(ge=30.0, le=160.0)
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
    predicted_elevated: bool
    explanation: list[ExplanationItem]
    disclaimer: str
