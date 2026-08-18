import type {
  ContentBlock,
  DatasetBySex,
  DatasetSummary,
  ExplorerRecord,
  FairnessRow,
  Findings,
  ImportanceRow,
  ModelMetrics,
  Persona,
  PredictResponse,
  TrainSummary,
} from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "";

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json() as Promise<T>;
}

export const api = {
  dataset: () => get<DatasetSummary>("/api/dataset"),
  datasetBySex: () => get<DatasetBySex>("/api/dataset/by_sex"),
  explorer: () => get<ExplorerRecord[]>("/api/explorer"),
  figure: (name: string) => `${BASE}/api/figures/${name}`,
  modelMetrics: () => get<Record<string, ModelMetrics>>("/api/models/metrics"),
  trainSummary: () => get<Record<string, TrainSummary> & { cv_auc: Record<string, number> }>("/api/models/summary"),
  fairness: () => get<FairnessRow[]>("/api/models/fairness"),
  importance: () => get<Record<"logistic" | "lightgbm", ImportanceRow[]>>("/api/models/importance"),
  predict: (profile: unknown) =>
    fetch(`${BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(profile),
    }).then((r) => {
      if (!r.ok) throw new Error(`predict: ${r.status}`);
      return r.json() as Promise<PredictResponse>;
    }),
  personas: () => get<Persona[]>("/api/predict/personas"),
  findings: () => get<Findings>("/api/findings"),
  research: () => get<ContentBlock>("/api/research"),
  methodology: () => get<ContentBlock>("/api/methodology"),
  ethics: () => get<ContentBlock>("/api/ethics"),
};
