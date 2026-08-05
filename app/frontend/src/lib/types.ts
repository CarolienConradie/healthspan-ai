export interface DatasetSummary {
  mean_age: number;
  n_analytic_outcome: number;
  n_elevated: number;
  n_respondents: number;
  prevalence_ci: [number, number];
  prevalence_female_pct: number;
  prevalence_male_pct: number;
  weighted_prevalence_pct: number;
}

export interface SexStat {
  prevalence_pct: number;
  ci_low: number;
  ci_high: number;
  n: number;
  n_positive: number;
}

export interface SexAssociation {
  or: number;
  ci_low: number;
  ci_high: number;
}

export interface DatasetBySex {
  overall_prevalence_pct: number;
  sex: Record<"Female" | "Male", SexStat>;
  associations: Record<"Female" | "Male", Record<string, SexAssociation>>;
}

export type ExplorerRecord = Record<string, string | number | null>;

export interface ModelMetrics {
  roc_auc: number;
  pr_auc: number;
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
  balanced_accuracy: number;
  brier: number;
}

export interface TrainSummary {
  train_rows: number;
  test_rows: number;
  features: number;
}

export interface FairnessRow {
  model: string;
  subgroup: string;
  value: string;
  n: number;
  n_positive: number;
  roc_auc: number;
  pr_auc: number;
  brier: number;
  warning: boolean;
}

export interface ImportanceRow {
  feature: string;
  mean_abs_shap: number;
}

export interface ExplanationItem {
  feature: string;
  value: number | string | null;
  contribution: number;
}

export interface PredictResponse {
  probability: number;
  predicted_elevated: boolean;
  explanation: ExplanationItem[];
  disclaimer: string;
}

export interface ResearchFigure {
  file: string;
  title: string;
  caption: string;
}

export interface ContentBlock {
  headline?: string;
  key_findings?: string[];
  limitations?: string[];
  figures?: ResearchFigure[];
  data?: string;
  target?: string;
  features?: string;
  models?: string;
  explainability?: string;
  fairness?: string;
  disclaimer?: string;
  privacy?: string;
  harms?: string;
  sources?: string[];
}

export const CATEGORIES = {
  sex: ["Female", "Male"],
  race_ethnicity: [
    "Mexican American",
    "Other Hispanic",
    "Non-Hispanic White",
    "Non-Hispanic Black",
    "Other Race (incl. Multi-racial)",
  ],
  education: [
    "Less than 9th grade",
    "9-11th grade",
    "High school graduate/GED",
    "Some college or AA degree",
    "College graduate or above",
  ],
  marital_status: [
    "Married",
    "Widowed",
    "Divorced",
    "Separated",
    "Never married",
    "Living with partner",
  ],
  told_trouble_sleeping: ["No", "Yes"],
  daytime_sleepiness: [
    "Never",
    "Rarely (1x/month)",
    "Sometimes (2-4x/month)",
    "Often (5-15x/month)",
    "Almost always (16-30x/month)",
  ],
  snoring_frequency: [
    "Never",
    "Rarely (1-2 nights/week)",
    "Occasionally (3-4 nights/week)",
    "Frequently (5+ nights/week)",
  ],
  snort_stop_breathing_frequency: [
    "Never",
    "Rarely (1-2 nights/week)",
    "Occasionally (3-4 nights/week)",
    "Frequently (5+ nights/week)",
  ],
  smoking_status: ["Every day", "Some days", "Not at all"],
  diabetes_status: ["No", "Yes", "Borderline"],
} as const;

export const CONDITIONS = [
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
] as const;
