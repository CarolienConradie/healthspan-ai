/**
 * Turn a profile from the form into the feature row the model scores.
 *
 * A port of the three derivations in `src/features/build_features.py`:
 * MET-minutes per week, an any-activity flag, and the chronic-condition count.
 * Everything else passes through under the same name.
 *
 * This is the part of browser scoring most likely to drift from Python, because
 * it is logic rather than arithmetic. The parity fixture covers it indirectly —
 * it is generated from the *already engineered* feature matrix — so these
 * derivations get their own tests in `features.test.ts` against the values the
 * Python implementation produces.
 */

/** MET scores from the NHANES GPAQ appendix. */
export const PA_MET: Record<string, number> = {
  pa_vigorous_work: 8.0,
  pa_moderate_work: 4.0,
  pa_walk_bicycle: 4.0,
  pa_vigorous_recreation: 8.0,
  pa_moderate_recreation: 4.0,
};

export const PA_DOMAINS = Object.keys(PA_MET);

/** Condition flags, in the order the feature matrix lists them. */
export const CONDITION_KEYS = [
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
  "cancer",
  "gout",
] as const;

export interface ProfileInput {
  [key: string]: number | string | string[] | undefined;
  conditions?: string[];
}

/**
 * MET-minutes per week and the any-active flag.
 *
 * A domain contributes only when the respondent reported being active in it.
 * Missing days or minutes count as zero, matching the Python, which fills them
 * before multiplying.
 */
export function derivePhysicalActivity(profile: ProfileInput): {
  pa_total_met_min: number;
  pa_any_active: number;
} {
  let total = 0;
  let anyActive = false;

  PA_DOMAINS.forEach((domain) => {
    const days = Number(profile[`${domain}_days`] ?? 0);
    const minutes = Number(profile[`${domain}_minutes`] ?? 0);
    const active = days > 0 && minutes > 0;
    if (active) {
      anyActive = true;
      total += days * minutes * PA_MET[domain];
    }
  });

  return { pa_total_met_min: total, pa_any_active: anyActive ? 1 : 0 };
}

/** Count of self-reported chronic conditions; absent counts as not present. */
export function deriveConditionCount(profile: ProfileInput): number {
  const selected = new Set(profile.conditions ?? []);
  return CONDITION_KEYS.reduce(
    (count, key) => count + (selected.has(key) ? 1 : 0),
    0,
  );
}

/**
 * The full feature row: the profile's own fields, the per-condition flags and
 * the three derived columns.
 */
export function toFeatureRow(
  profile: ProfileInput,
): Record<string, number | string | null> {
  const row: Record<string, number | string | null> = {};

  Object.entries(profile).forEach(([key, value]) => {
    if (key === "conditions" || Array.isArray(value)) return;
    if (value === undefined || value === "") {
      row[key] = null;
      return;
    }
    row[key] = value as number | string;
  });

  const selected = new Set(profile.conditions ?? []);
  CONDITION_KEYS.forEach((key) => {
    row[`condition_${key}`] = selected.has(key) ? 1 : 0;
  });

  const { pa_total_met_min, pa_any_active } = derivePhysicalActivity(profile);
  row.pa_total_met_min = pa_total_met_min;
  row.pa_any_active = pa_any_active;
  row.condition_count = deriveConditionCount(profile);

  return row;
}
