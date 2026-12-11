import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

// The pages fetch on mount. This suite is about the shell — which route
// renders, and what the nav offers — so the network is stubbed once and the
// pages are left to show their loading state.
beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(() => new Promise(() => {})),
  );
});

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
}

describe("navigation", () => {
  it("offers exactly the five destinations, in reading order", () => {
    renderAt("/");
    const nav = screen.getAllByRole("navigation")[0];
    const labels = Array.from(nav.querySelectorAll("a")).map((a) =>
      a.textContent?.trim(),
    );
    expect(labels).toEqual([
      "Home",
      "Findings",
      "Explore data",
      "Models",
      "Methods",
    ]);
  });

  it("does not surface the merged pages as separate destinations", () => {
    renderAt("/");
    const nav = screen.getAllByRole("navigation")[0];
    const hrefs = Array.from(nav.querySelectorAll("a")).map((a) =>
      a.getAttribute("href"),
    );
    // Methodology, Ethics and Data live inside Methods now. Their routes still
    // resolve (below), but re-adding them to the nav would restore the
    // overlapping pairs the merge removed.
    expect(hrefs).not.toContain("/methodology");
    expect(hrefs).not.toContain("/ethics");
    expect(hrefs).not.toContain("/data");
  });
});

describe("legacy routes", () => {
  // These redirect rather than 404 so links published before the merge — in the
  // README, the model card, or anyone's bookmarks — keep working.
  it.each(["/methodology", "/ethics", "/data"])(
    "%s lands on the Methods page",
    (path) => {
      renderAt(path);
      expect(
        screen.getByRole("heading", { name: "In one paragraph" }),
      ).toBeInTheDocument();
    },
  );

  it("keeps Fairness reachable even though it left the nav", () => {
    // Reached from the Models page rather than the top nav.
    renderAt("/fairness");
    expect(
      screen.getByRole("heading", {
        name: /what the shipped screening cut-off does/i,
      }),
    ).toBeInTheDocument();
  });
});

describe("routing", () => {
  it("shows a not-found page, not an empty one, for an unknown address", () => {
    renderAt("/no-such-page");
    // The route's sr-only h1 names it for screen readers; the card says it on screen.
    expect(screen.getByRole("heading", { level: 1, name: "Page not found" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 2, name: "Page not found" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /go to the home page/i })).toHaveAttribute("href", "/");
    expect(document.title).toBe("Page not found · HealthSpan AI");
  });

  it("titles a page the same with or without a trailing slash", () => {
    renderAt("/research/");
    expect(document.title).toBe("Findings · HealthSpan AI");
  });

  it("sends the removed What-if address to the Models page", () => {
    renderAt("/predict");
    expect(document.title).toBe("Models · HealthSpan AI");
    expect(screen.queryByRole("heading", { name: "Build a profile" })).not.toBeInTheDocument();
  });
});
