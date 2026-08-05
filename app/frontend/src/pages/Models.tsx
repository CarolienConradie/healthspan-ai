import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";
import type { ModelMetrics } from "../lib/types";

const METRICS: { key: keyof ModelMetrics; label: string }[] = [
  { key: "roc_auc", label: "ROC-AUC" },
  { key: "pr_auc", label: "PR-AUC" },
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall" },
  { key: "f1", label: "F1" },
  { key: "accuracy", label: "Accuracy" },
  { key: "balanced_accuracy", label: "Balanced accuracy" },
  { key: "brier", label: "Brier" },
];

export default function Models() {
  const metrics = useFetch(api.modelMetrics);
  const summary = useFetch(api.trainSummary);

  return (
    <div className="space-y-4">
      <Card title="Model performance (held-out test)">
        <State
          loading={metrics.loading}
          error={metrics.error}
        />
        {metrics.data && (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-slate-500 border-b">
                  <th className="py-2 pr-4">Model</th>
                  {METRICS.map((m) => (
                    <th key={m.key} className="py-2 pr-4">
                      {m.label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(metrics.data).map(([name, m]) => (
                  <tr key={name} className="border-b border-slate-100">
                    <td className="py-2 pr-4 font-medium">{name}</td>
                    {METRICS.map((mm) => (
                      <td key={mm.key} className="py-2 pr-4">
                        {Number(m[mm.key]).toFixed(3)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-xs text-slate-400 mt-2">
              Precision/recall/F1 at the fixed 0.5 threshold. Random forest
              predicts no positives at 0.5 (conservative probabilities under
              class imbalance) but is competitive on rank metrics.
            </p>
          </div>
        )}
      </Card>

      <Card title="Training details">
        <State
          loading={summary.loading}
          error={summary.error}
        />
        {summary.data && (
          <div className="space-y-2 text-sm">
            <p>
              Test split: {summary.data.logistic.test_rows.toLocaleString()} rows
              from {summary.data.logistic.test_rows + summary.data.logistic.train_rows.toLocaleString()} complete cases.
            </p>
            <p>Features: {summary.data.logistic.features}</p>
            <p className="font-medium">5-fold CV ROC-AUC (train split):</p>
            <ul className="list-disc list-inside">
              {Object.entries(summary.data.cv_auc).map(([name, auc]) => (
                <li key={name}>
                  {name}: {Number(auc).toFixed(3)}
                </li>
              ))}
            </ul>
            <p className="text-xs text-slate-500">
              Deployed model: isotonic-calibrated logistic regression (best
              ROC-AUC, fully interpretable).
            </p>
          </div>
        )}
      </Card>
    </div>
  );
}
