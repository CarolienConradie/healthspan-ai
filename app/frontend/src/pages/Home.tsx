import { Card, Stat, useFetch } from "../components";
import { api } from "../lib/api";
import type { SexAssociation } from "../lib/types";

const ASSOCIATION_ORDER = [
  "Trouble sleeping (OR)",
  "Physical activity (OR)",
  "Sleep hours (OR / h)",
  "Per extra condition (OR)",
  "Income-to-poverty ratio (OR)",
];

const SEX_CARDS = [
  {
    key: "Female" as const,
    name: "Women",
    blurb: "Analysed as a separate population",
    bar: "bg-brand-600",
  },
  {
    key: "Male" as const,
    name: "Men",
    blurb: "Analysed as a separate population",
    bar: "bg-brand-900",
  },
];

export default function Home() {
  const { data, error, loading } = useFetch(api.dataset);
  const bySex = useFetch(api.datasetBySex);

  const maxPrev = Math.max(
    1,
    ...SEX_CARDS.map((s) => (bySex.data ? bySex.data.sex[s.key].prevalence_pct : 1))
  );

  return (
    <div className="space-y-6">
      <Card title="What is HealthSpan AI?" eyebrow="Research & education">
        <p className="text-sm leading-relaxed text-ink-500">
          An explainable machine-learning platform exploring how sleep, physical
          activity, lifestyle, socioeconomic position and health relate to
          elevated depressive symptoms (PHQ-9 &ge; 10) among US adults, trained on
          seven analytic cycles of pooled public NHANES data (2005 to March 2020).
          Women and men are
          analysed and modelled as separate populations throughout. The Explorer
          also carries the 2021-2023 cycle as a reference-only surface, whose
          redesigned sleep and activity items are not comparable with earlier
          cycles.
        </p>
      </Card>

      {loading ? (
        <p className="text-sm text-ink-400">Loading&hellip;</p>
      ) : error ? (
        <p className="text-sm text-rose-600">{error}</p>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <Stat
            label="Weighted prevalence"
            value={`${data!.weighted_prevalence_pct.toFixed(1)}%`}
            sub={`95% CI ${data!.prevalence_ci[0].toFixed(1)}–${data!.prevalence_ci[1].toFixed(1)}`}
          />
          <Stat
            label="Respondents"
            value={data!.n_respondents.toLocaleString()}
            sub={`${data!.n_analytic_outcome.toLocaleString()} with a complete PHQ-9`}
            tone="ink"
          />
          <Stat
            label="By sex"
            value={`${data!.prevalence_female_pct.toFixed(1)}% / ${data!.prevalence_male_pct.toFixed(1)}%`}
            sub="Female / male weighted prevalence"
            tone="rose"
          />
        </div>
      )}

      <Card
        title="Prevalence by sex"
        eyebrow="PHQ-9 ≥ 10 · weighted estimates"
        aside={
          <a href="/explorer" className="text-sm font-medium text-brand-700 hover:text-brand-800">
            Explorer &rarr;
          </a>
        }
      >
        {bySex.loading ? (
          <p className="text-sm text-ink-400">Loading&hellip;</p>
        ) : bySex.error ? (
          <p className="text-sm text-rose-600">{bySex.error}</p>
        ) : (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {SEX_CARDS.map((s) => {
              const stat = bySex.data!.sex[s.key];
              return (
                <div key={s.key} className="card-pad rounded-2xl border border-ink-200/70 bg-ink-50/40">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="text-sm font-semibold text-ink-900">{s.name}</p>
                      <p className="text-xs text-ink-400">{s.blurb}</p>
                    </div>
                    <p className={`text-3xl font-bold tabular-nums tracking-tight ${s.key === "Female" ? "text-brand-700" : "text-brand-900"}`}>
                      {stat.prevalence_pct.toFixed(1)}%
                    </p>
                  </div>
                  <div className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-ink-100">
                    <div
                      className={`h-full rounded-full ${s.bar}`}
                      style={{ width: `${(stat.prevalence_pct / maxPrev) * 100}%` }}
                    />
                  </div>
                  <p className="mt-2 text-xs text-ink-400">
                    95% CI {stat.ci_low.toFixed(1)}&ndash;{stat.ci_high.toFixed(1)} &middot; n =
                    {stat.n.toLocaleString()} ({stat.n_positive.toLocaleString()} elevated)
                  </p>
                </div>
              );
            })}
          </div>
        )}
      </Card>

      <Card
        title="Key associations by sex"
        eyebrow="Weighted adjusted odds ratios"
        aside={
          <a href="/research" className="text-sm font-medium text-brand-700 hover:text-brand-800">
            Research &rarr;
          </a>
        }
      >
        {bySex.loading ? (
          <p className="text-sm text-ink-400">Loading&hellip;</p>
        ) : bySex.error ? (
          <p className="text-sm text-rose-600">{bySex.error}</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left">
                  <th className="th">Association</th>
                  <th className="th">Women</th>
                  <th className="th">Men</th>
                </tr>
              </thead>
              <tbody>
                {ASSOCIATION_ORDER.map((label) => {
                  const female: SexAssociation | undefined =
                    bySex.data!.associations.Female[label];
                  const male: SexAssociation | undefined =
                    bySex.data!.associations.Male[label];
                  if (!female || !male) return null;
                  return (
                    <tr key={label} className="tr-hover">
                      <td className="td font-medium text-ink-800">{label}</td>
                      <td className="td tabular-nums text-ink-600">
                        {female.or.toFixed(2)}
                        <span className="text-ink-400">
                          {" "}
                          ({female.ci_low.toFixed(2)}&ndash;{female.ci_high.toFixed(2)})
                        </span>
                      </td>
                      <td className="td tabular-nums text-ink-600">
                        {male.or.toFixed(2)}
                        <span className="text-ink-400">
                          {" "}
                          ({male.ci_low.toFixed(2)}&ndash;{male.ci_high.toFixed(2)})
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="mt-3 text-xs leading-relaxed text-ink-400">
              OR &lt; 1 means a lower likelihood of elevated symptoms; OR &gt; 1 a higher
              likelihood. Estimates are mutually adjusted for the other listed factors and
              use pooled NHANES survey weights.
            </p>
          </div>
        )}
      </Card>

      <Card title="Headline finding">
        <p className="text-sm leading-relaxed text-ink-500">
          The strongest predictor of elevated depressive symptoms is being told
          by a doctor that you have trouble sleeping &mdash; the largest
          association in both sexes, and more so for men (OR 5.3) than women
          (OR 3.5). Income and chronic conditions follow closely: prevalence is
          three to four times higher below the poverty line, and climbs with
          every additional condition.
        </p>
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <Stat
            label="Trouble sleeping"
            value="OR 5.3 / 3.5"
            sub="Men / women adjusted"
            tone="rose"
          />
          <Stat
            label="Income (PIR &lt;1.0)"
            value="20.0% / 12.1%"
            sub="Women / men prevalence"
            tone="ink"
          />
          <Stat
            label="Each extra condition"
            value="OR 1.31 / 1.24"
            sub="Men / women adjusted"
            tone="brand"
          />
        </div>
        <p className="mt-4 text-sm leading-relaxed text-ink-500">
          Sleep duration is also U-shaped &mdash; short (&lt;6h) and very long
          (&ge;9h) sleep both carry a higher likelihood than the 7-8 hour trough
          &mdash; but it is one of several factors, not the strongest. Use the{" "}
          <a href="/predict" className="font-medium text-brand-700 hover:text-brand-800">
            Predict
          </a>{" "}
          page to explore a synthetic profile with live explanations.
        </p>
      </Card>
    </div>
  );
}
