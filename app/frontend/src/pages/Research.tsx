import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";
import type { ResearchFigure } from "../lib/types";

function FigureCard({ fig }: { fig: ResearchFigure }) {
  return (
    <div className="card-pad rounded-2xl border border-ink-200/70 bg-ink-50/40">
      <img
        src={api.figure(fig.file)}
        alt={fig.title}
        className="w-full rounded-xl border border-ink-200/70 bg-white"
        loading="lazy"
      />
      <h3 className="mt-3 text-sm font-semibold text-ink-900">{fig.title}</h3>
      <p className="mt-1 text-xs leading-relaxed text-ink-500">{fig.caption}</p>
    </div>
  );
}

export default function Research() {
  const { data, error, loading } = useFetch(api.research);
  return (
    <div className="space-y-4">
      <State loading={loading} error={error} />
      {data && (
        <>
          <Card title="Headline">{data.headline}</Card>

          {(data.figures?.length ?? 0) > 0 && (
            <Card title="Findings at a glance">
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                {data.figures!.map((fig) => (
                  <FigureCard key={fig.file} fig={fig} />
                ))}
              </div>
            </Card>
          )}

          <Card title="Key findings">
            <ul className="list-disc list-inside text-sm text-slate-600 space-y-1">
              {data.key_findings?.map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ul>
          </Card>
          <Card title="Limitations">
            <ul className="list-disc list-inside text-sm text-slate-600 space-y-1">
              {data.limitations?.map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ul>
          </Card>
        </>
      )}
    </div>
  );
}
