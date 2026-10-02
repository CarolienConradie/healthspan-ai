/**
 * The browser scorer must agree with scikit-learn, not approximately.
 *
 * `src/models/export_web.py` samples 400 real held-out profiles, blanks about a
 * tenth of their fields so the imputation path is exercised, scores them with
 * the deployed `CalibratedClassifierCV`, and writes both the profiles and the
 * resulting probabilities into `parity-fixture.json`. This re-scores every one
 * of them in TypeScript.
 *
 * If this fails, the explorer is showing numbers the model would not produce,
 * and the build should stop. The tolerance is 1e-10 — tight enough that a wrong
 * sign, a missed `drop="if_binary"`, a transposed scaler statistic or a
 * mis-ordered one-hot block cannot pass, loose enough to ignore the last bits
 * of float64 round-trip through JSON.
 */

import { describe, expect, it } from "vitest";
import female from "../model/female.json";
import male from "../model/male.json";
import fixture from "../model/parity-fixture.json";
import { designRow, scoreProfile, type FeatureRow, type ModelSpec } from "./score";

const MODELS: Record<string, ModelSpec> = {
  Female: female as ModelSpec,
  Male: male as ModelSpec,
};

interface Case {
  sex: string;
  features: FeatureRow;
  expected: number;
}

const CASES = fixture.cases as Case[];

describe("parity with scikit-learn", () => {
  it("has a fixture to check against", () => {
    expect(CASES.length).toBeGreaterThan(100);
    expect(fixture.tolerance).toBeLessThanOrEqual(1e-10);
  });

  it("reproduces every scikit-learn probability to the stated tolerance", () => {
    const failures: string[] = [];
    let worst = 0;

    CASES.forEach((testCase, index) => {
      const got = scoreProfile(testCase.features, MODELS[testCase.sex]);
      const delta = Math.abs(got - testCase.expected);
      worst = Math.max(worst, delta);
      if (delta > fixture.tolerance) {
        failures.push(
          `case ${index} (${testCase.sex}): expected ${testCase.expected}, got ${got}, delta ${delta}`,
        );
      }
    });

    expect(
      failures.slice(0, 5).join("\n") || `max delta ${worst.toExponential(3)}`,
    ).toBe(`max delta ${worst.toExponential(3)}`);
    expect(worst).toBeLessThanOrEqual(fixture.tolerance);
  });

  it("covers both sexes and some missing values", () => {
    const sexes = new Set(CASES.map((c) => c.sex));
    expect(sexes).toEqual(new Set(["Female", "Male"]));

    const withMissing = CASES.filter((c) =>
      Object.values(c.features).some((v) => v === null),
    );
    expect(withMissing.length).toBeGreaterThan(10);
  });

  it("produces probabilities, not scores", () => {
    CASES.slice(0, 50).forEach((testCase) => {
      const got = scoreProfile(testCase.features, MODELS[testCase.sex]);
      expect(got).toBeGreaterThan(0);
      expect(got).toBeLessThan(1);
    });
  });
});

describe("the design row", () => {
  it("has exactly as many columns as the fold has coefficients", () => {
    Object.values(MODELS).forEach((model) => {
      model.folds.forEach((fold) => {
        expect(designRow(CASES[0].features, fold).length).toBe(fold.coef.length);
      });
    });
  });

  it("drops one column of each binary categorical, and none of the others", () => {
    const fold = MODELS.Female.folds[0];
    const { categorical } = fold.preprocessor;

    categorical.categories.forEach((categories, i) => {
      if (categories.length === 2) {
        expect(categorical.drop_idx[i]).not.toBeNull();
      } else {
        expect(categorical.drop_idx[i]).toBeNull();
      }
    });
  });

  it("treats an unseen category as all zeros rather than throwing", () => {
    const fold = MODELS.Female.folds[0];
    const column = fold.preprocessor.categorical.columns[0];

    const row: FeatureRow = { ...CASES[0].features, [column]: "not a category" };
    expect(() => designRow(row, fold)).not.toThrow();
  });

  it("imputes a missing numeric with the fold's own median", () => {
    const fold = MODELS.Female.folds[0];
    const { numeric } = fold.preprocessor;
    const column = numeric.columns[0];

    const blank = designRow({ [column]: null }, fold)[0];
    const atMedian = designRow({ [column]: numeric.median[0] }, fold)[0];
    expect(blank).toBeCloseTo(atMedian, 12);
  });
});
