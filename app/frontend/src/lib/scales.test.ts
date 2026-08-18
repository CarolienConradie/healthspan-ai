import { describe, expect, it } from "vitest";
import { axisCeiling, categoryPositions, linearScale, logScale } from "./scales";

describe("logScale", () => {
  it("places the domain endpoints at the range endpoints", () => {
    expect(logScale(0.3, [0.3, 6.5], [300, 940])).toBeCloseTo(300, 6);
    expect(logScale(6.5, [0.3, 6.5], [300, 940])).toBeCloseTo(940, 6);
  });

  it("places reciprocal effects equidistant from the null", () => {
    // The property the whole forest plot depends on: OR 2 and OR 0.5 are the
    // same effect size in opposite directions.
    const domain: [number, number] = [0.25, 4];
    const range: [number, number] = [0, 100];
    const null_ = logScale(1, domain, range);
    const doubled = logScale(2, domain, range);
    const halved = logScale(0.5, domain, range);
    expect(doubled - null_).toBeCloseTo(null_ - halved, 10);
  });

  it("is monotonically increasing", () => {
    const at = (v: number) => logScale(v, [0.3, 6.5], [0, 100]);
    expect(at(0.5)).toBeLessThan(at(1));
    expect(at(1)).toBeLessThan(at(3));
    expect(at(3)).toBeLessThan(at(6));
  });

  it("is not linear, so equal ratios span equal distance", () => {
    const at = (v: number) => logScale(v, [0.25, 16], [0, 100]);
    expect(at(2) - at(1)).toBeCloseTo(at(4) - at(2), 10);
    expect(at(4) - at(2)).toBeCloseTo(at(8) - at(4), 10);
  });

  it("returns the range start for a degenerate domain", () => {
    expect(logScale(1, [2, 2], [10, 90])).toBe(10);
  });
});

describe("linearScale", () => {
  it("maps the domain onto the range", () => {
    expect(linearScale(0, [0, 20], [250, 30])).toBeCloseTo(250, 6);
    expect(linearScale(20, [0, 20], [250, 30])).toBeCloseTo(30, 6);
    expect(linearScale(10, [0, 20], [250, 30])).toBeCloseTo(140, 6);
  });

  it("handles an inverted range, as SVG y-axes require", () => {
    // Larger values must sit higher on screen, i.e. at a smaller y.
    expect(linearScale(15, [0, 20], [250, 30])).toBeLessThan(
      linearScale(5, [0, 20], [250, 30]),
    );
  });

  it("returns the range start for a degenerate domain", () => {
    expect(linearScale(5, [5, 5], [0, 100])).toBe(0);
  });
});

describe("axisCeiling", () => {
  it("rounds up to the next step so the peak is not against the frame", () => {
    expect(axisCeiling(15.4)).toBe(20);
    expect(axisCeiling(11.9)).toBe(15);
    expect(axisCeiling(20)).toBe(20);
  });

  it("never returns zero, which would make the scale undefined", () => {
    expect(axisCeiling(0)).toBe(5);
    expect(axisCeiling(-3)).toBe(5);
    expect(axisCeiling(Number.NaN)).toBe(5);
  });
});

describe("categoryPositions", () => {
  it("spreads categories evenly across the range inclusive of both ends", () => {
    const positions = categoryPositions(5, [60, 610]);
    expect(positions).toHaveLength(5);
    expect(positions[0]).toBeCloseTo(60, 6);
    expect(positions[4]).toBeCloseTo(610, 6);
    const gaps = positions.slice(1).map((p, i) => p - positions[i]);
    gaps.forEach((gap) => expect(gap).toBeCloseTo(gaps[0], 10));
  });

  it("handles a single category without dividing by zero", () => {
    expect(categoryPositions(1, [10, 90])).toEqual([10]);
  });
});
