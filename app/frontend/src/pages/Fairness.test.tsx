import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import Fairness, { gapIsReal } from "./Fairness";
import type { FairnessRow } from "../lib/types";

function row(over: Partial<FairnessRow> = {}): FairnessRow {
  return {
    model: "Female",
    subgroup: "income_group",
    value: "<1.0",
    n: 743,
    n_positive: 146,
    roc_auc: 0.776,
    pr_auc: 0.465,
    brier: 0.132,
    observed_rate: 0.1965,
    expected_rate: 0.1797,
    oe_ratio: 1.11,
    calibration_intercept: 0.08,
    calibration_slope: 1.02,
    threshold: 0.0769,
    sensitivity: 0.918,
    specificity: 0.4,
    ppv: 0.26,
    flagged_rate: 0.683,
    sensitivity_lo: 0.859,
    sensitivity_hi: 0.964,
    warning: false,
    ...over,
  };
}

// The real shape of the finding: a wide, non-overlapping gap by income.
const ROWS: FairnessRow[] = [
  row(),
  row({
    value: ">=4.0",
    n: 868,
    n_positive: 40,
    brier: 0.041,
    observed_rate: 0.0461,
    oe_ratio: 0.99,
    sensitivity: 0.455,
    sensitivity_lo: 0.267,
    sensitivity_hi: 0.675,
    flagged_rate: 0.164,
  }),
  row({
    model: "Male",
    value: "<1.0",
    oe_ratio: 1.23,
    sensitivity: 0.918,
    sensitivity_lo: 0.843,
    sensitivity_hi: 0.976,
  }),
  row({ subgroup: "overall", value: "Female", sensitivity: 0.783 }),
];

function mockApi(rows: FairnessRow[] = ROWS) {
  vi.stubGlobal(
    "fetch",
    vi.fn(() =>
      Promise.resolve({ ok: true, json: () => Promise.resolve(rows) }),
    ),
  );
}

beforeEach(() => mockApi());

describe("gapIsReal", () => {
  it("is true when the best and worst intervals do not overlap", () => {
    expect(gapIsReal([ROWS[0], ROWS[1]])).toBe(true);
  });

  it("is false when the intervals overlap", () => {
    const overlapping = [
      row({ sensitivity: 0.7, sensitivity_lo: 0.5, sensitivity_hi: 0.85 }),
      row({
        value: ">=4.0",
        sensitivity: 0.6,
        sensitivity_lo: 0.4,
        sensitivity_hi: 0.8,
      }),
    ];
    expect(gapIsReal(overlapping)).toBe(false);
  });

  it("ignores subgroups too small to interpret", () => {
    // The tiny band has the lowest sensitivity by far; excluding it is what
    // stops a 17-case subgroup driving a published claim.
    const withTiny = [
      ROWS[0],
      row({
        value: "3.0-3.99",
        warning: true,
        sensitivity: 0.05,
        sensitivity_lo: 0.0,
        sensitivity_hi: 0.2,
      }),
    ];
    expect(gapIsReal(withTiny)).toBe(false);
  });

  it("is false when a subgroup has no interval at all", () => {
    const noInterval = [
      row({ sensitivity_lo: null, sensitivity_hi: null }),
      row({ value: ">=4.0", sensitivity_lo: null, sensitivity_hi: null }),
    ];
    expect(gapIsReal(noInterval)).toBe(false);
  });

  it("is false with fewer than two comparable rows", () => {
    expect(gapIsReal([ROWS[0]])).toBe(false);
  });
});

describe("the detection gap", () => {
  it("reports the gap as real when the intervals separate", async () => {
    render(<Fairness />);
    await waitFor(() =>
      expect(screen.getByText(/do not\s+overlap/)).toBeInTheDocument(),
    );
  });

  it("says so honestly when the intervals overlap instead", async () => {
    mockApi([
      row({ sensitivity: 0.7, sensitivity_lo: 0.5, sensitivity_hi: 0.85 }),
      row({
        value: ">=4.0",
        sensitivity: 0.6,
        sensitivity_lo: 0.4,
        sensitivity_hi: 0.8,
      }),
    ]);
    render(<Fairness />);
    await waitFor(() =>
      expect(
        screen.getByText(/not established beyond sampling noise/),
      ).toBeInTheDocument(),
    );
  });

  it("shows the cut-off it was evaluated at, not a nominal 0.5", async () => {
    render(<Fairness />);
    await waitFor(() =>
      expect(screen.getByText(/deployed cut-off of 0\.077/)).toBeInTheDocument(),
    );
  });

  it("switches to the male model when asked", async () => {
    render(<Fairness />);
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Male" })).toBeInTheDocument(),
    );
    await userEvent.click(screen.getByRole("button", { name: "Male" }));

    // The male row's O/E of 1.23 is the real miscalibration, and it must be
    // reachable from the UI rather than living only in the model card.
    await waitFor(() => expect(screen.getAllByText("1.23").length).toBeGreaterThan(0));
  });
});

describe("the Brier caveat", () => {
  // This is the correction the project published. If the explanation is ever
  // dropped, the Brier column goes back to being read as a fairness finding.
  it("explains that Brier is bounded by the base rate", async () => {
    render(<Fairness />);
    await waitFor(() =>
      expect(screen.getByText(/bounded by the\s+base rate/)).toBeInTheDocument(),
    );
  });

  it("states that no single cut-off removes the gap", async () => {
    render(<Fairness />);
    await waitFor(() =>
      expect(
        screen.getByText(/No single cut-off removes the detection gap/),
      ).toBeInTheDocument(),
    );
  });
});

describe("the subgroup table", () => {
  it("renders a dash rather than NaN when an interval is missing", async () => {
    mockApi([row({ sensitivity_lo: null, sensitivity_hi: null })]);
    render(<Fairness />);
    await waitFor(() => expect(screen.getAllByText("-").length).toBeGreaterThan(0));
    expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();
  });

  it("orders income bands by income, not alphabetically", async () => {
    render(<Fairness />);
    await waitFor(() => expect(screen.getAllByRole("table").length).toBe(2));

    const firstTable = screen.getAllByRole("table")[0];
    const labels = Array.from(
      firstTable.querySelectorAll("tbody th"),
    ).map((cell) => cell.textContent?.trim());

    // "<1.0" sorts last as a string; it must come first as income.
    expect(labels[0]).toMatch(/^<1\.0/);
  });
});
