import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

/**
 * The static demo: every read answered from `public/data`, no API.
 *
 * `api.ts` decides its mode when the module loads, so each test sets the env
 * and then imports fresh. Fetch is answered from the real exported files —
 * the ones Vercel will serve — so a route with no file, or a page that still
 * needs the server, fails here rather than on the live site.
 */

// import.meta.url is not a file: URL under jsdom, so resolve from the test file.
const PUBLIC = resolve(__dirname, "../public");

function serveExportedFiles() {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (!url.startsWith("/data/")) {
      return { ok: false, status: 599, json: async () => ({}) };
    }
    try {
      const body = JSON.parse(readFileSync(`${PUBLIC}${url}`, "utf8"));
      return { ok: true, status: 200, json: async () => body };
    } catch {
      return { ok: false, status: 404, json: async () => ({}) };
    }
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

async function load<T>(module: string, staticMode = true): Promise<T> {
  vi.resetModules();
  if (staticMode) vi.stubEnv("VITE_STATIC_DATA", "1");
  return (await import(/* @vite-ignore */ module)) as T;
}

type ApiModule = typeof import("./lib/api");

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("api in static mode", () => {
  it("maps each route to its exported file", async () => {
    const { dataUrl, STATIC_DATA } = await load<ApiModule>("./lib/api");
    expect(STATIC_DATA).toBe(true);
    expect(dataUrl("/api/dataset/by_sex")).toBe("/data/api/dataset/by_sex.json");
  });

  it("finds an exported file for every read the client can make", async () => {
    const fetchMock = serveExportedFiles();
    const { api } = await load<ApiModule>("./lib/api");
    // Every reader on the client, so a new method without an export fails here.
    const readers = Object.entries(api).filter(([name]) => name !== "predict");
    expect(readers.map(([name]) => name)).toEqual([
      "dataset",
      "datasetBySex",
      "explorer",
      "modelMetrics",
      "fairness",
      "importance",
      "personas",
      "findings",
      "research",
      "methodology",
      "ethics",
    ]);
    for (const [name, read] of readers) {
      await expect((read as () => Promise<unknown>)(), name).resolves.toBeTruthy();
    }
    for (const [url] of fetchMock.mock.calls) {
      expect(String(url)).toMatch(/^\/data\/api\/.+\.json$/);
    }
  });

  it("never posts to /api/predict", async () => {
    const fetchMock = serveExportedFiles();
    const { api } = await load<ApiModule>("./lib/api");
    await expect(api.predict({ sex: "Female" })).rejects.toThrow(/static demo/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("leaves API mode as it was", async () => {
    const { dataUrl, STATIC_DATA } = await load<ApiModule>("./lib/api", false);
    expect(STATIC_DATA).toBe(false);
    expect(dataUrl("/api/dataset")).toBe("/api/dataset");
  });
});

describe("every page in static mode", () => {
  const ROUTES = ["/", "/research", "/explorer", "/models", "/fairness", "/methods", "/predict"];

  it.each(ROUTES)("%s loads from the exported files alone", async (route) => {
    const fetchMock = serveExportedFiles();
    const { default: App } = await load<typeof import("./App")>("./App");
    render(
      <MemoryRouter initialEntries={[route]}>
        <App />
      </MemoryRouter>,
    );
    await waitFor(() => expect(screen.queryByText(/Loading/)).not.toBeInTheDocument(), {
      timeout: 5000,
    });
    expect(screen.queryByText(/Failed to load/)).not.toBeInTheDocument();
    const results = await Promise.all(fetchMock.mock.results.map((r) => r.value));
    for (const result of results) expect(result.ok).toBe(true);
  });
});

describe("What-if in static mode", () => {
  it("scores in the browser and says what the full app adds", async () => {
    const fetchMock = serveExportedFiles();
    const { default: Predict } = await load<typeof import("./pages/Predict")>(
      "./pages/Predict",
    );
    render(<Predict />);

    // The personas come from the exported file, not the API.
    await userEvent.click(await screen.findByRole("button", { name: /well-rested/i }));
    await userEvent.click(screen.getByRole("button", { name: /run the model/i }));

    await waitFor(() =>
      expect(screen.getByText(/Scored in your browser/)).toBeInTheDocument(),
    );
    expect(screen.getByText(/static demo, which has no server/)).toBeInTheDocument();
    expect(screen.queryByText(/did not answer/)).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(fetchMock.mock.calls.map(([url]) => String(url))).toEqual([
      "/data/api/predict/personas.json",
    ]);
  });
});
