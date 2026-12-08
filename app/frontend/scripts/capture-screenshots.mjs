/**
 * Capture README screenshots from a running dev server.
 *
 *   npm run screenshots            # against http://localhost:5176
 *   npm run screenshots -- <url>
 *
 * Requires the API and the frontend to be running (see the README). Writes PNGs
 * to docs/images/, which the README links to. Kept as a script rather than a
 * manual step so the screenshots can be refreshed when the UI changes instead
 * of quietly going stale.
 */
import { mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = dirname(fileURLToPath(import.meta.url));
const outDir = resolve(here, "../../../docs/images");
// Matches the dev server default in vite.config.ts.
const base = process.argv[2] ?? "http://localhost:5176";

const targets = [
  { path: "/research", file: "findings.png", height: 2400 },
  { path: "/models", file: "models.png", height: 1900 },
  // The what-if page is only worth showing with a result on screen; loading it
  // cold captures an empty panel that says nothing about what the page does.
  { path: "/predict", file: "predict.png", height: 1500, run: true },
];

await mkdir(outDir, { recursive: true });
const browser = await chromium.launch();

for (const { path, file, height, run } of targets) {
  const page = await browser.newPage({
    viewport: { width: 1440, height },
    deviceScaleFactor: 2,
    // Fixed, so numbers the page formats itself (37,191) read the same on any
    // machine. Number inputs still follow the OS region on macOS.
    locale: "en-US",
  });
  await page.goto(`${base}${path}`, { waitUntil: "networkidle" });

  if (run) {
    await page.getByRole("button", { name: /short sleeper/i }).click();
    await page.getByRole("button", { name: /run the model/i }).click();
    await page.getByText(/where this profile sits/i).waitFor();
  }

  // Data arrives asynchronously; give the charts a beat to draw.
  await page.waitForTimeout(1200);
  await page.screenshot({ path: resolve(outDir, file) });
  console.log(`captured ${file}`);
  await page.close();
}

await browser.close();
