import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import Predict, {
  featureLabel,
  formatAnswer,
  hasInterval,
  missRatio,
} from "./Predict";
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
  probability_lo: 0.0891,
  probability_hi: 0.1687,
  interval_method: "rao-wu-rescaled-bootstrap",
  interval_replicates: 200,
  interval_meaning:
    "How much this estimate would move if the survey had sampled different communities — not a range for an individual's own risk, which is far wider.",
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
    // The probability now shares its element with the design-based interval,
    // so match the content of that node rather than requiring it to stand alone.
    expect(
      screen.getByText((_, node) => node?.textContent === "12.3% (8.9–16.9%)"),
    ).toBeTruthy();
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

describe("factor rows carry the profile's answer", () => {
  // An inactive profile is pushed up by pa_any_active = 0. The row used to show
  // only "pa any active  +0.30" in red, which reads as *activity raised the
  // risk* — the opposite of what the model found, and of the project's own
  // published result that activity is protective. Naming the answer fixes it.
  it("reads an inactive profile as inactive, not as activity raising risk", async () => {
    mockApi({
      explanation: [{ feature: "pa_any_active", value: 0, contribution: 0.3 }],
    });
    render(<Predict />);
    await runModel();
    const row = await screen.findByText(/Physically active:/);
    expect(row).toHaveTextContent("Physically active: No");
    expect(document.body.textContent).not.toMatch(/pa any active/i);
  });

  it("does the same for conditions the profile does not have", async () => {
    mockApi({
      explanation: [{ feature: "condition_asthma", value: 0, contribution: 0.02 }],
    });
    render(<Predict />);
    await runModel();
    expect(await screen.findByText(/Asthma:/)).toHaveTextContent("Asthma: No");
  });
});

describe("featureLabel / formatAnswer", () => {
  it("turns the model's 0/1 flags into yes/no", () => {
    expect(formatAnswer("pa_any_active", 0)).toBe("No");
    expect(formatAnswer("pa_any_active", 1)).toBe("Yes");
    expect(formatAnswer("condition_heart_attack", 1)).toBe("Yes");
  });

  it("leaves a count as a number, even though it shares the condition_ prefix", () => {
    expect(formatAnswer("condition_count", 2)).toBe("2");
  });

  it("formats numbers and passes categorical answers through", () => {
    expect(formatAnswer("sleep_hours", 5)).toBe("5");
    expect(formatAnswer("bmi", 28.13)).toBe("28.1");
    expect(formatAnswer("marital_status", "Married")).toBe("Married");
    expect(formatAnswer("bmi", null)).toBe("—");
  });

  it("names variables for a reader", () => {
    expect(featureLabel("pa_any_active")).toBe("Physically active");
    // No colon inside a label: the row appends ": <answer>" after it.
    expect(featureLabel("told_trouble_sleeping")).toBe("Trouble sleeping (told a doctor)");
    expect(featureLabel("condition_heart_attack")).toBe("Heart attack");
    // Unlisted variables stay readable rather than disappearing.
    expect(featureLabel("some_new_variable")).toBe("some new variable");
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

describe("the design-based interval", () => {
  it("shows the range beside the probability", async () => {
    render(<Predict />);
    await runModel();
    await waitFor(() =>
      expect(screen.getByText(/8\.9–16\.9%/)).toBeInTheDocument(),
    );
  });

  it("says the range is about the model, not the person", async () => {
    // The distinction readers get wrong. If this text is ever dropped, the page
    // starts implying a personal risk range, which the ethics document forbids.
    render(<Predict />);
    await runModel();
    await waitFor(() =>
      expect(
        screen.getByText(/not a range for an individual's own risk/),
      ).toBeInTheDocument(),
    );
  });

  it("says how many resamples the bounds came from", async () => {
    render(<Predict />);
    await runModel();
    await waitFor(() =>
      expect(screen.getByText(/200 resamples/)).toBeInTheDocument(),
    );
  });

  it("renders the probability normally when no interval is served", async () => {
    // A deployment without the replicate artifacts still answers; the page must
    // degrade to a bare probability rather than printing "null" or NaN.
    mockApi({
      probability_lo: null,
      probability_hi: null,
      interval_method: null,
      interval_replicates: null,
      interval_meaning: null,
    });
    render(<Predict />);
    await runModel();

    await waitFor(() => expect(screen.getAllByText(/12\.3%/).length).toBeGreaterThan(0));
    expect(screen.queryByText(/null/)).not.toBeInTheDocument();
    expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Why there is a range/)).not.toBeInTheDocument();
  });
});

describe("hasInterval", () => {
  it("is false when either bound is missing", () => {
    expect(hasInterval({ ...RESULT, probability_lo: null })).toBe(false);
    expect(hasInterval({ ...RESULT, probability_hi: null })).toBe(false);
  });

  it("is true when both bounds are present", () => {
    expect(hasInterval(RESULT)).toBe(true);
  });

  it("treats a zero lower bound as present, not missing", () => {
    // 0 is falsy; a `!result.probability_lo` check would drop a legitimate
    // interval that starts at zero.
    expect(hasInterval({ ...RESULT, probability_lo: 0 })).toBe(true);
  });
});

describe("scoring without waiting for the API", () => {
  it("shows a probability from the browser while the API is still answering", async () => {
    // A free-tier API can take a minute to wake. The number must not wait for it.
    let release: (value: unknown) => void = () => {};
    const pending = new Promise((resolve) => {
      release = resolve;
    });
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/personas")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve([]) });
        }
        if (url.includes("/defaults")) {
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ defaults: {}, note: "" }),
          });
        }
        return pending.then(() => ({
          ok: true,
          json: () => Promise.resolve(RESULT),
        }));
      }),
    );

    render(<Predict />);
    await runModel();

    await waitFor(() =>
      expect(screen.getByText(/Scored in your browser/)).toBeInTheDocument(),
    );
    expect(screen.getByText(/may be waking from\s+sleep/)).toBeInTheDocument();

    release(null);
    // Once the API answers, the full result replaces the local-only card.
    await waitFor(() =>
      expect(screen.queryByText(/Scored in your browser/)).not.toBeInTheDocument(),
    );
    expect(screen.getByText(/Where this profile sits/)).toBeInTheDocument();
  });

  it("keeps the browser-scored number when the API never answers", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/personas")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve([]) });
        }
        if (url.includes("/defaults")) {
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ defaults: {}, note: "" }),
          });
        }
        return Promise.reject(new Error("API asleep"));
      }),
    );

    render(<Predict />);
    await runModel();

    await waitFor(() =>
      expect(screen.getByText(/Scored in your browser/)).toBeInTheDocument(),
    );
    // And it must say plainly what is missing rather than implying a full result.
    expect(
      screen.getByText(/SHAP explanation, population\s+percentile/),
    ).toBeInTheDocument();
  });
});
