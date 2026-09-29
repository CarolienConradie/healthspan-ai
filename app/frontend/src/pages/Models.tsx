import { Link } from "react-router-dom";
import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";
import type { DelongResult, ModelMetrics, OperatingPoint } from "../lib/types";

const LABELS: Record<string, string> = {
  logistic: "Logistic regression",
  random_forest: "Random forest",
  lightgbm: "LightGBM",
};

const ACCENT = "#0ea5e9";
const MUTED = "#cbd5e1";

function isModel(key: string): boolean {
  return !key.startsWith("_");
}

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

interface IntervalDatum {
  name: string;
  point: number;
  lo: number;
  hi: number;
}

/**
 * Point-and-interval (forest) plot, drawn directly as SVG.
 *
 * Recharts' ErrorBar misplaces the whiskers under a vertical-layout scatter,
 * and this is the one chart where the whiskers carry the message — the whole
 * claim is that the intervals overlap. Hand-drawing it keeps the geometry
 * exact and costs less than working around the library.
 */
function IntervalPlot({ data, domain }: { data: IntervalDatum[]; domain: [number, number] }) {
  const width = 720;
  const rowHeight = 46;
  const labelWidth = 150;
  const padRight = 24;
  const axisHeight = 30;
  const height = data.length * rowHeight + axisHeight;
  const plotWidth = width - labelWidth - padRight;

  const [min, max] = domain;
  const x = (value: number) => labelWidth + ((value - min) / (max - min)) * plotWidth;

  const ticks = Array.from({ length: 5 }, (_, i) => min + ((max - min) * i) / 4);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      width="100%"
      role="img"
      aria-label="How well each model separates cases from non-cases, with the range each score is likely to sit in"
    >
      {ticks.map((t) => (
        <g key={t}>
          <line
            x1={x(t)}
            x2={x(t)}
            y1={8}
            y2={data.length * rowHeight}
            stroke="#e2e8f0"
            strokeDasharray="3 3"
          />
          <text
            x={x(t)}
            y={data.length * rowHeight + 20}
            textAnchor="middle"
            fontSize={12}
            fill="#64748b"
          >
            {t.toFixed(3)}
          </text>
        </g>
      ))}

      {data.map((d, i) => {
        const y = i * rowHeight + rowHeight / 2;
        return (
          <g key={d.name}>
            <text x={labelWidth - 12} y={y + 4} textAnchor="end" fontSize={12} fill="#334155">
              {d.name}
            </text>
            <line x1={x(d.lo)} x2={x(d.hi)} y1={y} y2={y} stroke="#334155" strokeWidth={1.5} />
            <line x1={x(d.lo)} x2={x(d.lo)} y1={y - 6} y2={y + 6} stroke="#334155" strokeWidth={1.5} />
            <line x1={x(d.hi)} x2={x(d.hi)} y1={y - 6} y2={y + 6} stroke="#334155" strokeWidth={1.5} />
            <circle cx={x(d.point)} cy={y} r={6} fill={ACCENT} />
            <title>{`${d.name}: ${d.point.toFixed(4)} (95% CI ${d.lo.toFixed(4)}-${d.hi.toFixed(4)})`}</title>
          </g>
        );
      })}

      <text
        x={labelWidth + plotWidth / 2}
        y={height - 1}
        textAnchor="middle"
        fontSize={12}
        fill="#64748b"
      >
        How well the model separates cases from non-cases (ROC-AUC)
      </text>
    </svg>
  );
}

interface GroupedDatum {
  name: string;
  tuned: number;
  default: number;
}

/**
 * Grouped bar chart for the sensitivity comparison, drawn as SVG.
 *
 * Both charts on this page are hand-drawn rather than pulled from a chart
 * library: the geometry is simple, it keeps the bundle small, and it avoids
 * depending on a library whose bar and error-bar rendering had to be worked
 * around anyway.
 */
function SensitivityChart({ data }: { data: GroupedDatum[] }) {
  const width = 720;
  const height = 260;
  const padLeft = 48;
  const padRight = 16;
  const padTop = 12;
  const padBottom = 46;
  const plotWidth = width - padLeft - padRight;
  const plotHeight = height - padTop - padBottom;

  const groupWidth = plotWidth / data.length;
  const barWidth = Math.min(56, groupWidth / 3);
  const y = (value: number) => padTop + plotHeight * (1 - value);
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      width="100%"
      role="img"
      aria-label="Share of cases caught at the default 50% cut-off versus a cut-off tuned for screening"
    >
      {ticks.map((t) => (
        <g key={t}>
          <line x1={padLeft} x2={width - padRight} y1={y(t)} y2={y(t)} stroke="#e2e8f0" />
          <text x={padLeft - 8} y={y(t) + 4} textAnchor="end" fontSize={12} fill="#64748b">
            {`${(t * 100).toFixed(0)}%`}
          </text>
        </g>
      ))}

      {data.map((d, i) => {
        const centre = padLeft + groupWidth * (i + 0.5);
        const bars = [
          { key: "default", value: d.default, fill: MUTED, offset: -barWidth * 0.55 },
          { key: "tuned", value: d.tuned, fill: ACCENT, offset: barWidth * 0.55 },
        ];
        return (
          <g key={d.name}>
            {bars.map((b) => (
              <g key={b.key}>
                <rect
                  x={centre + b.offset - barWidth / 2}
                  y={y(b.value)}
                  width={barWidth}
                  height={Math.max(0, padTop + plotHeight - y(b.value))}
                  fill={b.fill}
                  rx={3}
                >
                  <title>{`${d.name} — ${b.key}: ${(b.value * 100).toFixed(1)}%`}</title>
                </rect>
                <text
                  x={centre + b.offset}
                  y={y(b.value) - 5}
                  textAnchor="middle"
                  fontSize={11}
                  fill="#334155"
                >
                  {`${(b.value * 100).toFixed(0)}%`}
                </text>
              </g>
            ))}
            <text
              x={centre}
              y={height - padBottom + 18}
              textAnchor="middle"
              fontSize={12}
              fill="#334155"
            >
              {d.name}
            </text>
          </g>
        );
      })}

      <line
        x1={padLeft}
        x2={width - padRight}
        y1={padTop + plotHeight}
        y2={padTop + plotHeight}
        stroke="#94a3b8"
      />
    </svg>
  );
}

export default function Models() {
  const metrics = useFetch(api.modelMetrics);
  const findingsData = useFetch(api.findings);
  const importance = useFetch(api.importance);
  const findings = findingsData.data;

  const raw = (metrics.data ?? {}) as Record<string, unknown>;
  const models = Object.keys(raw).filter(isModel);
  const delong = (raw._delong ?? {}) as Record<string, DelongResult>;
  const prevalence = raw._prevalence as { weighted: number; unweighted: number } | undefined;

  const intervalData: IntervalDatum[] = models.map((name) => {
    const m = raw[name] as ModelMetrics;
    return {
      name: LABELS[name] ?? name,
      point: m.roc_auc.point,
      lo: m.roc_auc.lo,
      hi: m.roc_auc.hi,
    };
  });

  const thresholdData = models.map((name) => {
    const m = raw[name] as ModelMetrics;
    return {
      name: LABELS[name] ?? name,
      tuned: m.operating_points.target_sensitivity.sensitivity,
      default: m.operating_points.default.sensitivity,
    };
  });

  return (
    <div className="space-y-4">
      <Card title="How well do the models actually work?">
        <State loading={metrics.loading} error={metrics.error} />
        {intervalData.length > 0 && (
          <>
            <p className="text-xs text-slate-600 mb-3">
              We tested three different prediction methods on the same group of
              people, none of whom were used to build them. The dot is each
              method&rsquo;s score; the line through it is the range the true
              score is likely to sit in. All three lines overlap almost
              completely &mdash; meaning the differences between these methods
              are too small to be real.
            </p>
            <IntervalPlot data={intervalData} domain={[0.75, 0.88]} />
          </>
        )}
      </Card>

      {Object.keys(delong).length > 0 && (
        <Card title="Are the models actually different?">
          <p className="text-xs text-slate-600 mb-3">
            A formal test of whether the small differences above are real or
            just noise. All three methods are scored on exactly the same people,
            which is what makes the comparison fair. This test is unweighted, so
            the gaps here will not match the survey-weighted figures in the
            table above — it answers whether the models can be told apart, not
            what their population discrimination is.
          </p>
          <div
            className="overflow-x-auto"
            tabIndex={0}
            role="region"
            aria-label="Model comparison test, scrollable"
          >
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-slate-600 border-b">
                  <th scope="col" className="py-2 pr-4">Comparison</th>
                  <th scope="col" className="py-2 pr-4">Difference</th>
                  <th scope="col" className="py-2 pr-4">Chance of a fluke</th>
                  <th scope="col" className="py-2 pr-4">Verdict</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(delong).map(([pair, d]) => (
                  <tr key={pair} className="border-b border-slate-100">
                    <td className="py-2 pr-4">{pair.replace(/_vs_/, " vs ").replace(/_/g, " ")}</td>
                    <td className="py-2 pr-4 tabular-nums">{d.difference.toFixed(4)}</td>
                    <td className="py-2 pr-4 tabular-nums">{d.p_value.toFixed(3)}</td>
                    <td className="py-2 pr-4">
                      <span
                        className={
                          d.p_value < 0.05
                            ? "text-amber-700"
                            : "text-slate-600"
                        }
                      >
                        {d.p_value < 0.05 ? "a real difference" : "too small to call"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-600 mt-3">
            No pair of methods is meaningfully different. Picking the
            &ldquo;best&rdquo; one here would mean reading noise as signal
            &mdash; so the one we actually use is the simplest and easiest to
            explain, not the one with the highest score.
          </p>
        </Card>
      )}

      <Card title="The threshold matters more than the model">
        {thresholdData.length > 0 && (
          <>
            <p className="text-xs text-slate-600 mb-3">
              {prevalence
                ? `At ${pct(prevalence.weighted)} weighted prevalence, `
                : "At roughly 9% prevalence, "}
              only about 8 people in 100 have symptoms. So if you only flag
              someone when the model is more than 50% sure &mdash; the usual
              default &mdash; you flag almost nobody. Lowering that bar to catch
              4 in 5 cases changes nothing about the models and everything about
              what they do.
            </p>
            <SensitivityChart data={thresholdData} />
            <div className="flex gap-4 text-xs text-slate-600 mt-2">
              <span className="flex items-center gap-1.5">
                <span className="inline-block w-3 h-3 rounded-sm" style={{ background: MUTED }} />
                Cases caught at the 50% default
              </span>
              <span className="flex items-center gap-1.5">
                <span className="inline-block w-3 h-3 rounded-sm" style={{ background: ACCENT }} />
                Cases caught at the tuned bar
              </span>
            </div>
          </>
        )}
      </Card>

      {findings && (
        <Card title="What the modelling could not settle">
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div>
                <h3 className="text-sm font-semibold text-ink-900">
                  Performance drops on a future wave
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-ink-500">
                  Trained on people surveyed in 2005&ndash;2016 and then tested
                  on a later group it had never seen, the score falls to{" "}
                  {findings.temporal.logistic
                    ? findings.temporal.logistic.roc_auc.toFixed(3)
                    : "—"}{" "}
                  &mdash; a drop of{" "}
                  {findings.temporal.logistic ? findings.temporal.logistic.drop.toFixed(3) : "—"}.
                  The random-split figures above are optimistic by about that much.
                </p>
              </div>
              <div>
                <h3 className="text-sm font-semibold text-ink-900">
                  Tuning bought almost nothing
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-ink-500">
                  We ran 30 rounds of automatic fine-tuning on each method. The
                  best it managed was a 0.007 improvement &mdash; essentially
                  nothing. The limit here is what people can tell you about
                  themselves in a survey, not how clever the model is.
                </p>
              </div>
          </div>
        </Card>
      )}

      <Card title="What the models pay attention to">
        <p className="text-sm leading-relaxed text-ink-500">
          Averaged over everyone in the held-out set, how much each answer moves
          the model&rsquo;s output. The two models were fitted independently, so
          the fact that they agree on what matters is a check in itself.
        </p>
        {importance.data && (
          <div className="mt-4 grid grid-cols-1 gap-6 md:grid-cols-2">
            {(["logistic", "lightgbm"] as const).map((model) => (
              <div key={model}>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                  {LABELS[model] ?? model}
                </h3>
                <ul className="space-y-1 text-sm">
                  {(importance.data?.[model] ?? []).slice(0, 10).map((row, i) => (
                    <li
                      key={i}
                      className="flex justify-between border-b border-slate-100 py-0.5"
                    >
                      <span className="text-slate-600">
                        {row.feature.replace(/^(num|bin|cat)__/, "").replace(/_/g, " ")}
                      </span>
                      <span className="font-mono text-xs text-slate-600">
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

      <Card title="Does it work equally well for everyone?">
        <p className="text-sm leading-relaxed text-ink-500">
          Overall accuracy can hide a model that works well for one group and
          badly for another, so performance is measured separately across 34
          subgroups &mdash; by sex, age, ethnicity, education and income. It is
          weakest for the lowest-income respondents, who also have the highest
          rate of symptoms.
        </p>
        <Link
          to="/fairness"
          className="mt-3 inline-block text-sm font-medium text-brand hover:underline"
        >
          See the full subgroup breakdown &rarr;
        </Link>
      </Card>

      <Card title="What that trade-off costs">
        {models.length > 0 && (
          <div
            className="overflow-x-auto"
            tabIndex={0}
            role="region"
            aria-label="Screening operating points, scrollable"
          >
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-slate-600 border-b">
                  <th scope="col" className="py-2 pr-4">Model</th>
                  <th scope="col" className="py-2 pr-4">Flags above</th>
                  <th scope="col" className="py-2 pr-4">Caught</th>
                  <th scope="col" className="py-2 pr-4">Correctly cleared</th>
                  <th scope="col" className="py-2 pr-4">Right when it flags</th>
                  <th scope="col" className="py-2 pr-4">Share flagged</th>
                </tr>
              </thead>
              <tbody>
                {models.map((name) => {
                  const op: OperatingPoint = (raw[name] as ModelMetrics).operating_points
                    .target_sensitivity;
                  return (
                    <tr key={name} className="border-b border-slate-100">
                      <td className="py-2 pr-4 font-medium">{LABELS[name] ?? name}</td>
                      <td className="py-2 pr-4 tabular-nums">{op.threshold.toFixed(4)}</td>
                      <td className="py-2 pr-4 tabular-nums">{pct(op.sensitivity)}</td>
                      <td className="py-2 pr-4 tabular-nums">{pct(op.specificity)}</td>
                      <td className="py-2 pr-4 tabular-nums">{pct(op.ppv)}</td>
                      <td className="py-2 pr-4 tabular-nums">{pct(op.flagged_rate)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="mt-3 text-xs leading-relaxed text-slate-600">
              <strong>Caught</strong> is the share of people with symptoms the
              model finds. <strong>Correctly cleared</strong> is the share
              without symptoms it leaves alone. <strong>Right when it
              flags</strong> is how often a flag is correct &mdash; and at
              roughly 1 in 6, most flags are wrong. That is the price of catching
              four cases in five, and it is why this is a prompt for a
              conversation and never a decision about a person.
            </p>
          </div>
        )}
      </Card>
    </div>
  );
}
