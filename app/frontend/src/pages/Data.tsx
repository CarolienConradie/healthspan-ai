import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";

export default function Data() {
  const dataset = useFetch(api.dataset);
  const importance = useFetch(api.importance);

  return (
    <div className="space-y-4">
      <Card title="Dataset summary">
        <State
          loading={dataset.loading}
          error={dataset.error}
        />
        {dataset.data && (
          <dl className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
            <div className="border border-slate-200 rounded p-3">
              <dt className="text-slate-500">Respondents</dt>
              <dd className="font-semibold">
                {dataset.data.n_respondents.toLocaleString()}
              </dd>
            </div>
            <div className="border border-slate-200 rounded p-3">
              <dt className="text-slate-500">Complete PHQ-9</dt>
              <dd className="font-semibold">
                {dataset.data.n_analytic_outcome.toLocaleString()}
              </dd>
            </div>
            <div className="border border-slate-200 rounded p-3">
              <dt className="text-slate-500">Elevated symptoms</dt>
              <dd className="font-semibold">
                {dataset.data.n_elevated.toLocaleString()}
              </dd>
            </div>
            <div className="border border-slate-200 rounded p-3">
              <dt className="text-slate-500">Mean age</dt>
              <dd className="font-semibold">{dataset.data.mean_age}</dd>
            </div>
          </dl>
        )}
        <p className="mt-3 text-xs leading-relaxed text-ink-400">
          The headline statistics above cover the analytic 2005-2020 subset
          (8 cycles). The pooled file also carries the 2021-2023 cycle as a
          dataset-only reference surface in the Explorer; its redesigned sleep
          and physical-activity items are not comparable with earlier cycles.
        </p>
      </Card>

      <Card title="Top features (mean |SHAP|)">
        <State
          loading={importance.loading}
          error={importance.error}
        />
        {importance.data && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {(["logistic", "lightgbm"] as const).map((model) => (
              <div key={model}>
                <h3 className="text-sm font-semibold text-brand-dark mb-2">
                  {model}
                </h3>
                <ul className="space-y-1 text-sm">
                  {(importance.data?.[model] ?? []).slice(0, 12).map((row, i) => (
                    <li key={i} className="flex justify-between border-b border-slate-100 py-0.5">
                      <span className="text-slate-600">
                        {row.feature.replace(/^(num|bin|cat)__/, "").replace(/_/g, " ")}
                      </span>
                      <span className="font-mono text-slate-400">
                        {row.mean_abs_shap.toFixed(3)}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
