/**
 * End-to-end parity: a whole profile, as the form builds it, scored in the
 * browser against the probability the API returns for the same profile.
 *
 * `score.parity.test.ts` starts from the engineered feature matrix, so it
 * cannot catch a mistake in the engineering. These cases start where the user
 * does — raw answers, a list of conditions, five physical-activity domains —
 * and go through the same derivations the Python pipeline applies.
 */

import { describe, expect, it } from "vitest";
import female from "../model/female.json";
import male from "../model/male.json";
import fixture from "../model/profile-fixture.json";
import { deriveConditionCount, derivePhysicalActivity, toFeatureRow } from "./features";
import { scoreProfile, type ModelSpec } from "./score";

const MODELS: Record<string, ModelSpec> = {
  Female: female as ModelSpec,
  Male: male as ModelSpec,
};

interface ProfileCase {
  profile: Record<string, number | string | string[]>;
  expected: number;
}

const CASES = fixture.cases as ProfileCase[];

describe("whole-profile parity with the API", () => {
  it("reproduces the API's probability for every profile", () => {
    let worst = 0;
    const failures: string[] = [];

    CASES.forEach((testCase, index) => {
      const row = toFeatureRow(testCase.profile);
      const got = scoreProfile(row, MODELS[String(testCase.profile.sex)]);
      const delta = Math.abs(got - testCase.expected);
      worst = Math.max(worst, delta);
      if (delta > fixture.tolerance) {
        failures.push(
          `profile ${index}: expected ${testCase.expected}, got ${got}, delta ${delta}`,
        );
      }
    });

    expect(failures.slice(0, 3).join("\n")).toBe("");
    expect(worst).toBeLessThanOrEqual(fixture.tolerance);
  });

  it("covers profiles with conditions and with activity", () => {
    const withConditions = CASES.filter(
      (c) => (c.profile.conditions as string[]).length > 0,
    );
    const withActivity = CASES.filter(
      (c) => Number(c.profile.pa_vigorous_work_days ?? 0) > 0,
    );
    expect(withConditions.length).toBeGreaterThan(5);
    expect(withActivity.length).toBeGreaterThan(5);
  });
});

describe("the derivations", () => {
  it("sums MET-minutes only over domains that are actually active", () => {
    const { pa_total_met_min, pa_any_active } = derivePhysicalActivity({
      pa_vigorous_work_days: 3,
      pa_vigorous_work_minutes: 30, // 3 * 30 * 8 = 720
      pa_moderate_work_days: 0,
      pa_moderate_work_minutes: 60, // zero days, so contributes nothing
      pa_walk_bicycle_days: 5,
      pa_walk_bicycle_minutes: 20, // 5 * 20 * 4 = 400
    });

    expect(pa_total_met_min).toBe(1120);
    expect(pa_any_active).toBe(1);
  });

  it("needs both days and minutes before a domain counts", () => {
    const noMinutes = derivePhysicalActivity({
      pa_vigorous_work_days: 4,
      pa_vigorous_work_minutes: 0,
    });
    expect(noMinutes.pa_total_met_min).toBe(0);
    expect(noMinutes.pa_any_active).toBe(0);
  });

  it("counts conditions, ignoring anything not on the list", () => {
    expect(
      deriveConditionCount({ conditions: ["asthma", "stroke", "not_a_condition"] }),
    ).toBe(2);
    expect(deriveConditionCount({})).toBe(0);
  });

  it("turns each selected condition into its own flag", () => {
    const row = toFeatureRow({ conditions: ["asthma", "cancer"] });

    expect(row.condition_asthma).toBe(1);
    expect(row.condition_cancer).toBe(1);
    expect(row.condition_stroke).toBe(0);
    expect(row.condition_count).toBe(2);
  });

  it("does not leak the conditions array into the feature row", () => {
    const row = toFeatureRow({ conditions: ["asthma"], age_years: 40 });
    expect(row.conditions).toBeUndefined();
    expect(row.age_years).toBe(40);
  });
});
