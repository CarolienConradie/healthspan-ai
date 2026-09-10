import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import Predict, { missRatio } from "./Predict";
import type { PredictResponse } from "../lib/types";

const RESULT: PredictResponse = {
  probability: 0.1234,
  predicted_elevated: true,
  disclaimer: "Research/education only. This is an estimated likelihood.",
  percentile: 87.4,
  population_median: 0.0632,
  screening_threshold: 0.0774,
  flagged_per_1000: 374,
  found_per_1000: 80,
  explanation: [
    { feature: "told_trouble_sleeping", value: "Yes", contribution: 0.91 },
    { feature: "poverty_income_ratio", value: 1.2, contribution: 0.34 },
    { feature: "pa_any_active", value: 1, contribution: -0.22 },
  ],
};

function mockApi(result: Partial<PredictResponse> = {}) {
  vi.stubGlobal(
    "fetch",
    vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      const body = url.includes("/personas")
        ? []
        : url.includes("/defaults")
          ? { defaults: {}, note: "" }
          : { ...RESULT, ...result };
      return Promise.resolve({ ok: true, json: () => Promise.resolve(body) });
    }),
  );
}

async function runModel() {
  const button = await screen.findByRole("button", { name: /run the model/i });
  await userEvent.click(button);
}

beforeEach(() => mockApi());

describe("the disclaimer", () => {
  // The ethics document commits to this: the page never presents a verdict
  // about a person, and the disclaimer travels with every result. A regression
  // here is not cosmetic.
  it("is shown with the result, using the text the API supplied", async () => {
    render(<Predict />);
    await runModel();
    await waitFor(() =>
      expect(screen.getByText(/Disclaimer:/)).toBeInTheDocument(),
    );
    expect(screen.getByText(RESULT.disclaimer)).toBeInTheDocument();
  });

  it("never calls the output a diagnosis", async () => {
    render(<Predict />);
    await runModel();
    await waitFor(() =>
      expect(screen.getByText(/Disclaimer:/)).toBeInTheDocument(),
    );
    expect(document.body.textContent).not.toMatch(/\bdiagnos(is|e|ed)\b/i);
  });
});

describe("the cost of the cut-off", () => {
  // These figures were hard-coded from the pooled model. Once the cut-off
  // became sex-specific they described a different operating point than the
  // threshold printed beside them, so they now come from the response.
  it("reports the operating point the API returned, not a constant", async () => {
    render(<Predict />);
    await runModel();
    await waitFor(() => expect(screen.getByText("374")).toBeInTheDocument());
    expect(screen.getByText("80")).toBeInTheDocument();
    // The superseded pooled constants must not reappear.
    expect(document.body.textContent).not.toContain("366 people");
    expect(document.body.textContent).not.toContain("only 63");
  });

  it("tracks a different sex's operating point", async () => {
    mockApi({ screening_threshold: 0.0434, flagged_per_1000: 371, found_per_1000: 43 });
    render(<Predict />);
    await runModel();
    await waitFor(() => expect(screen.getByText("371")).toBeInTheDocument());
    expect(screen.getByText("43")).toBeInTheDocument();
    expect(screen.getByText("4.3%")).toBeInTheDocument();
  });
});

describe("the result", () => {
  it("places the profile against the population rather than reporting a bare number", async () => {
    render(<Predict />);
    await runModel();
    await waitFor(() => expect(screen.getByText("87%")).toBeInTheDocument());
    expect(screen.getByText("12.3%")).toBeInTheDocument();
    expect(screen.getByText("6.3%")).toBeInTheDocument();
  });

  it("surfaces the contributing factors", async () => {
    render(<Predict />);
    await runModel();
    await waitFor(() =>
      expect(
        screen.getByRole("heading", { name: /which factors moved the output/i }),
      ).toBeInTheDocument(),
    );
  });
});

describe("errors", () => {
  it("shows the failure instead of a result when the API is unavailable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/personas") || url.includes("/defaults")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve([]) });
        }
        return Promise.resolve({ ok: false, status: 503, json: () => Promise.resolve({}) });
      }),
    );
    render(<Predict />);
    await runModel();
    await waitFor(() =>
      expect(screen.getByText(/503/)).toBeInTheDocument(),
    );
    expect(screen.queryByText(/Disclaimer:/)).not.toBeInTheDocument();
  });
});

describe("missRatio", () => {
  it("expresses the false-positive share as a readable ratio", () => {
    expect(missRatio(374, 80)).toBe("4 in every 5");
    expect(missRatio(366, 63)).toBe("5 in every 6");
  });

  it("degrades rather than dividing by zero", () => {
    expect(missRatio(0, 0)).toBe("most");
    expect(missRatio(100, 100)).toBe("most");
  });
});
