import type {
  ContentBlock,
  DatasetBySex,
  DatasetSummary,
  ExplorerRecord,
  FairnessRow,
  Findings,
  ImportanceRow,
  ModelMetrics,
} from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "";

/**
 * Static mode: the public demo, built with `npm run build:static`, has no
 * server. Every page only reads, so each read is answered by the
 * API's own response, exported ahead of time to `public/data/` by
 * `python -m app.backend.static_export`. The file is named after the route —
 * `/api/dataset/by_sex` is `data/api/dataset/by_sex.json` — so adding a route
 * needs no table here, only a re-export.
 */
export const STATIC_DATA = import.meta.env.VITE_STATIC_DATA === "1";

export function dataUrl(path: string): string {
  return STATIC_DATA ? `${import.meta.env.BASE_URL}data${path}.json` : `${BASE}${path}`;
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(dataUrl(path));
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json() as Promise<T>;
}

export const api = {
  dataset: () => get<DatasetSummary>("/api/dataset"),
  datasetBySex: () => get<DatasetBySex>("/api/dataset/by_sex"),
  explorer: () => get<ExplorerRecord[]>("/api/explorer"),
  modelMetrics: () => get<Record<string, ModelMetrics>>("/api/models/metrics"),
  fairness: () => get<FairnessRow[]>("/api/models/fairness"),
  importance: () => get<Record<"logistic" | "lightgbm", ImportanceRow[]>>("/api/models/importance"),
  findings: () => get<Findings>("/api/findings"),
  research: () => get<ContentBlock>("/api/research"),
  methodology: () => get<ContentBlock>("/api/methodology"),
  ethics: () => get<ContentBlock>("/api/ethics"),
};
