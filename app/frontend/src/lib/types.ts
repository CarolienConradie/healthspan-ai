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

/**
 * One grouped prevalence cell.
 *
 * `suppressed` cells carry their denominator but no estimate: the group is too
 * small for a published figure, and blanking it is what stops a single
 * respondent reading as a precise population number.
 */
export type ExplorerRecord = Record<string, string | number | boolean | null>;

/** A point estimate with its 95% percentile-bootstrap interval. */
export interface Interval {
  point: number;
  lo: number;
  hi: number;
  n_boot?: number;
}

/** Confusion-matrix-derived metrics at one decision threshold. */
export interface OperatingPoint {
  threshold: number;
  sensitivity: number;
  specificity: number;
  ppv: number;
  npv: number;
  f1: number;
  balanced_accuracy: number;
  flagged_rate: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface ModelMetrics {
  roc_auc: Interval;
  pr_auc: Interval;
  brier: Interval;
  operating_points: Record<string, OperatingPoint>;
  thresholds_selected_on_train: Record<string, number>;
}

/** DeLong test for two correlated ROC curves on the same held-out rows. */
export interface DelongResult {
  auc_a: number;
  auc_b: number;
  difference: number;
  se: number;
  z: number;
  p_value: number;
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
  // Unweighted, respondent-level, kept for continuity with earlier reports.
  roc_auc: number;
  pr_auc: number;
  brier: number;
  // Survey-weighted, because the deployed cut-off was itself selected on
  // weighted data. oe_ratio is calibration-in-the-large: 1.0 is perfect, and
  // unlike Brier it does not move with the subgroup's prevalence.
  observed_rate: number;
  expected_rate: number;
  oe_ratio: number;
  calibration_intercept: number;
  calibration_slope: number;
  // The model as it ships: metrics at that sex's own screening cut-off.
  threshold: number;
  sensitivity: number;
  specificity: number;
  ppv: number;
  flagged_rate: number;
  sensitivity_lo: number | null;
  sensitivity_hi: number | null;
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
  /** Share of held-out respondents of the same sex with a lower predicted risk. */
  percentile: number;
  /** Median predicted risk for that sex, so the number has a reference point. */
  population_median: number;
  /** The tuned screening cut-off actually used, not 0.5. */
  screening_threshold: number;
  /** People flagged per 1,000 screened at that cut-off. */
  flagged_per_1000: number;
  /** How many of those flagged actually have elevated symptoms. */
  found_per_1000: number;
  /**
   * Design-based interval on the estimate, from Rao-Wu replicate weights.
   * Null when the replicate artifacts are absent — the probability is still
   * served without them.
   *
   * This is uncertainty about the *model* under the survey's sampling design,
   * not a range for an individual's outcome. `interval_meaning` carries the
   * API's own wording for that distinction and should be shown with it.
   */
  probability_lo: number | null;
  probability_hi: number | null;
  interval_method: string | null;
  interval_replicates: number | null;
  interval_meaning: string | null;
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

export interface Persona {
  id: string;
  label: string;
  summary: string;
  profile: Record<string, number | string | string[]>;
}

export interface EffectEstimate {
  or: number;
  lo: number;
  hi: number;
  p: number;
}

export interface Effect {
  label: string;
  direction: "risk" | "protective";
  female: EffectEstimate;
  male: EffectEstimate;
}

export interface GroupPrevalence {
  group: string;
  female: number;
  male: number;
}

export interface FindingsModel {
  name: string;
  roc_auc: number;
  lo: number;
  hi: number;
  pr_auc: number;
  sensitivity_default: number;
  sensitivity_tuned: number;
  ppv_tuned: number;
  threshold: number;
}

export interface RankedEstimate {
  or: number;
  lo: number;
  hi: number;
  p: number;
  e_value: number;
  significant: boolean;
}

export interface RankedFactor {
  term: string;
  label: string;
  category: "structural" | "behavioural" | "clinical";
  note: string;
  female?: RankedEstimate;
  male?: RankedEstimate;
  magnitude: number;
  min_e_value: number;
  rank: number;
}

export interface Findings {
  headline: {
    n_respondents: number;
    n_elevated: number;
    weighted_prevalence: number;
    prevalence_female: number;
    prevalence_male: number;
    cycles: string[];
    years: number;
  };
  effects: Effect[];
  ranking: RankedFactor[];
  categories: Record<string, { mean_magnitude: number; max_magnitude: number; n_factors: number }>;
  sleep: GroupPrevalence[];
  income: GroupPrevalence[];
  models: FindingsModel[];
  delong: Record<string, DelongResult>;
  temporal: Record<string, { roc_auc: number; drop: number }>;
  deployed: Record<string, { roc_auc: number; calibration: string }>;
  treatment_gap: TreatmentGap;
}

export interface CoverageRow {
  group: string;
  n: number;
  coverage?: number;
  ci_low?: number;
  ci_high?: number;
  suppressed: boolean;
}

export interface TreatmentGap {
  n_symptomatic: number;
  coverage_all_adults: number;
  coverage_symptomatic: number;
  coverage_symptomatic_ci: [number, number];
  coverage_not_symptomatic: number;
  untreated_share: number;
  widest_disparity: {
    stratum: string | null;
    spread: number;
    highest?: CoverageRow;
    lowest?: CoverageRow;
  };
  strata: Record<string, CoverageRow[]>;
  caveat: string;
}
