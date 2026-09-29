import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";

export default function Fairness() {
  const { data, error, loading } = useFetch(api.fairness);
  return (
    <div className="space-y-4">
      <Card title="Fairness / subgroup performance">
        <p className="text-sm text-slate-600 mb-3">
          Held-out test performance of the deployed (calibrated logistic) models.
          Each sex is scored with its own sex-specific model. A subgroup is
          flagged as too small to interpret when n &lt; 100 or fewer than 20
          positive cases.
        </p>
        <State loading={loading} error={error} />
        {data && (
          <div
            className="overflow-x-auto"
            tabIndex={0}
            role="region"
            aria-label="Subgroup performance, scrollable"
          >
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-slate-600 border-b">
                  <th scope="col" className="py-2 pr-4">Model</th>
                  <th scope="col" className="py-2 pr-4">Subgroup</th>
                  <th scope="col" className="py-2 pr-4">Value</th>
                  <th scope="col" className="py-2 pr-4">N</th>
                  <th scope="col" className="py-2 pr-4">Positives</th>
                  <th scope="col" className="py-2 pr-4">ROC-AUC</th>
                  <th scope="col" className="py-2 pr-4">PR-AUC</th>
                  <th scope="col" className="py-2 pr-4">Brier</th>
                  <th scope="col" className="py-2 pr-4">Flag</th>
                </tr>
              </thead>
              <tbody>
                {data.map((r, i) => (
                  <tr key={i} className="border-b border-slate-100">
                    <td className="py-2 pr-4">{r.model}</td>
                    <td className="py-2 pr-4">{r.subgroup}</td>
                    <td className="py-2 pr-4">{String(r.value)}</td>
                    <td className="py-2 pr-4">{r.n}</td>
                    <td className="py-2 pr-4">{r.n_positive}</td>
                    <td className="py-2 pr-4">
                      {r.roc_auc != null ? Number(r.roc_auc).toFixed(3) : "-"}
                    </td>
                    <td className="py-2 pr-4">
                      {r.pr_auc != null ? Number(r.pr_auc).toFixed(3) : "-"}
                    </td>
                    <td className="py-2 pr-4">{Number(r.brier).toFixed(3)}</td>
                    <td className="py-2 pr-4">{r.warning ? "⚠" : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="text-xs text-slate-600 mt-3">
          Note: calibration (Brier) is worse for low-income and less-educated
          groups, so individual probabilities should be interpreted with care.
        </p>
      </Card>
    </div>
  );
}
