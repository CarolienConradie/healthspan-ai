import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";

/**
 * How the study was done, and what it must not be used for.
 *
 * Methodology and ethics were separate pages saying overlapping things to the
 * same reader. Method and its limits belong together: the reason this work
 * refuses individual-level use *is* a methodological fact about it.
 */
function Section({ title, body }: { title: string; body?: string }) {
  if (!body) return null;
  return (
    <div>
      <h3 className="text-sm font-semibold text-ink-900">{title}</h3>
      <p className="mt-1 text-sm leading-relaxed text-ink-500">{body}</p>
    </div>
  );
}

export default function Methods() {
  const methodology = useFetch(api.methodology);
  const ethics = useFetch(api.ethics);
  const dataset = useFetch(api.dataset);

  const m = methodology.data as Record<string, string> | undefined;
  const e = ethics.data as Record<string, string | string[]> | undefined;

  return (
    <div className="space-y-4">
      <State loading={methodology.loading} error={methodology.error} />

      <Card title="In one paragraph">
        <p className="text-base leading-relaxed text-ink-900">
          We pooled 15 years of a US national health survey, kept the adults who
          completed a standard depression questionnaire, and measured which
          things go together with a high score. Because the survey oversamples
          some groups on purpose, every figure is weighted to represent the
          country rather than the people who happened to be asked. Because it is
          a snapshot, it can show what travels together but not what causes what.
        </p>
      </Card>

      {dataset.data && (
        <Card title="The sample">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-xl border border-ink-200/70 bg-ink-50/40 px-4 py-3">
              <div className="text-xs uppercase tracking-wide text-slate-500">
                People surveyed
              </div>
              <div className="mt-1 text-2xl font-semibold tabular-nums text-ink-900">
                {dataset.data.n_respondents?.toLocaleString?.() ?? "—"}
              </div>
            </div>
            <div className="rounded-xl border border-ink-200/70 bg-ink-50/40 px-4 py-3">
              <div className="text-xs uppercase tracking-wide text-slate-500">
                Completed the questionnaire
              </div>
              <div className="mt-1 text-2xl font-semibold tabular-nums text-ink-900">
                {dataset.data.n_analytic_outcome?.toLocaleString?.() ?? "—"}
              </div>
            </div>
            <div className="rounded-xl border border-ink-200/70 bg-ink-50/40 px-4 py-3">
              <div className="text-xs uppercase tracking-wide text-slate-500">
                With symptoms
              </div>
              <div className="mt-1 text-2xl font-semibold tabular-nums text-ink-900">
                {dataset.data.n_elevated?.toLocaleString?.() ?? "—"}
              </div>
            </div>
            <div className="rounded-xl border border-ink-200/70 bg-ink-50/40 px-4 py-3">
              <div className="text-xs uppercase tracking-wide text-slate-500">
                Average age
              </div>
              <div className="mt-1 text-2xl font-semibold tabular-nums text-ink-900">
                {dataset.data.mean_age ?? "—"}
              </div>
            </div>
          </div>
        </Card>
      )}

      {m && (
        <Card title="Method">
          <div className="space-y-4">
            <Section title="Data" body={m.data} />
            <Section title="What we counted as symptoms" body={m.target} />
            <Section title="What we measured" body={m.features} />
            <Section title="Models" body={m.models} />
            <Section title="Weighting" body={m.weighting} />
            <Section title="Validation" body={m.validation} />
          </div>
        </Card>
      )}

      {e && (
        <Card title="Limits and responsible use">
          <div className="space-y-4">
            <Section title="What this is not" body={e.disclaimer as string} />
            <Section
              title="Why there is no personal risk score"
              body={e.individual_use as string}
            />
            <Section title="Privacy" body={e.privacy as string} />
            <Section title="Where it could do harm" body={e.harms as string} />
          </div>
          {Array.isArray(e.sources) && (
            <div className="mt-4">
              <h3 className="text-sm font-semibold text-ink-900">Sources</h3>
              <ul className="mt-1 list-inside list-disc space-y-1 text-sm text-ink-500">
                {(e.sources as string[]).map((source) => (
                  <li key={source}>{source}</li>
                ))}
              </ul>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
