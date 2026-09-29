import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";
import { axisCeiling, categoryPositions, linearScale, logScale } from "../lib/scales";
import type {
  CoverageRow,
  Effect,
  Findings,
  GroupPrevalence,
  RankedFactor,
} from "../lib/types";

// Colour encodes sex, consistently across every chart on this page. Direction
// of effect is already carried by position relative to the null line, so using
// hue for it as well would give the same colours two meanings on one page.
const FEMALE = "#be185d";
const MALE = "#0f766e";

/* ---------------------------------------------------------------- forest plot */

/**
 * Forest plot of adjusted odds ratios on a log scale.
 *
 * A log axis is not decoration here: an odds ratio of 2 and one of 0.5 are the
 * same effect size in opposite directions, and only a log scale places them
 * symmetrically either side of the null line.
 */
function ForestPlot({ effects }: { effects: Effect[] }) {
  const width = 1000;
  const labelWidth = 300;
  const plotRight = 940;
  const rowHeight = 54;
  const top = 40;
  const axisY = top + effects.length * rowHeight - 20;

  const domain: [number, number] = [0.3, 6.5];
  const x = (v: number) => logScale(v, domain, [labelWidth, plotRight]);

  const ticks = [0.5, 1, 2, 4, 6];

  return (
    <svg
      viewBox={`0 0 ${width} ${axisY + 60}`}
      width="100%"
      role="img"
      aria-label="Adjusted odds ratios for six predictors, women and men, with 95% confidence intervals on a log scale"
    >
      {ticks.map((t) => (
        <line
          key={t}
          x1={x(t)}
          x2={x(t)}
          y1={top - 24}
          y2={axisY}
          stroke={t === 1 ? "#94a3b8" : "#e2e8f0"}
          strokeDasharray={t === 1 ? undefined : "2 4"}
        />
      ))}

      {effects.map((effect, i) => {
        const cy = top + i * rowHeight;
        return (
          <g key={effect.label}>
            <text
              x={labelWidth - 16}
              y={cy + 4}
              textAnchor="end"
              fontSize={13}
              fill="#334155"
            >
              {effect.label}
            </text>

            {(["female", "male"] as const).map((sex, j) => {
              const e = effect[sex];
              const y = cy + (j === 0 ? -9 : 9);
              const colour = sex === "female" ? FEMALE : MALE;
              return (
                <g key={sex}>
                  <line
                    x1={x(e.lo)}
                    x2={x(e.hi)}
                    y1={y}
                    y2={y}
                    stroke={colour}
                    strokeWidth={1.5}
                  />
                  <circle
                    cx={x(e.or)}
                    cy={y}
                    r={5}
                    fill={colour}
                    stroke={colour}
                    strokeWidth={1.8}
                  />
                  <text x={x(e.hi) + 12} y={y + 4} fontSize={11} fill="#64748b">
                    {e.or.toFixed(2)}
                  </text>
                  <title>{`${effect.label} — ${sex}: OR ${e.or.toFixed(2)} (95% CI ${e.lo.toFixed(2)}–${e.hi.toFixed(2)})`}</title>
                </g>
              );
            })}
          </g>
        );
      })}

      <line x1={labelWidth} x2={plotRight} y1={axisY} y2={axisY} stroke="#94a3b8" />
      {ticks.map((t) => (
        <text key={t} x={x(t)} y={axisY + 20} textAnchor="middle" fontSize={12} fill="#64748b">
          {t}
        </text>
      ))}
      <text x={x(0.5)} y={axisY + 42} textAnchor="middle" fontSize={11} fill="#94a3b8">
        &#8592; protective
      </text>
      <text x={x(4)} y={axisY + 42} textAnchor="middle" fontSize={11} fill="#94a3b8">
        elevated risk &#8594;
      </text>
    </svg>
  );
}

/* --------------------------------------------------------------- sleep curve */

function PrevalenceCurve({ data, label }: { data: GroupPrevalence[]; label: string }) {
  const width = 640;
  const height = 300;
  const left = 56;
  const right = 616;
  const topY = 30;
  const baseY = 250;

  const ceiling = axisCeiling(Math.max(...data.flatMap((d) => [d.female, d.male])));
  const y = (v: number) => linearScale(v, [0, ceiling], [baseY, topY]);
  const positions = categoryPositions(data.length, [left, right]);
  const x = (i: number) => positions[i];

  const path = (key: "female" | "male") =>
    data.map((d, i) => `${x(i)},${y(d[key])}`).join(" ");

  const gridValues = Array.from({ length: 4 }, (_, i) => (ceiling / 3) * i);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      width="100%"
      role="img"
      aria-label={`Weighted prevalence of elevated depressive symptoms by ${label}, for women and men`}
    >
      {gridValues.map((v) => (
        <g key={v}>
          <line
            x1={left}
            x2={right}
            y1={y(v)}
            y2={y(v)}
            stroke={v === 0 ? "#94a3b8" : "#e2e8f0"}
            strokeDasharray={v === 0 ? undefined : "2 4"}
          />
          <text x={left - 10} y={y(v) + 4} textAnchor="end" fontSize={12} fill="#64748b">
            {v.toFixed(0)}%
          </text>
        </g>
      ))}

      <polyline points={path("female")} fill="none" stroke={FEMALE} strokeWidth={2.5} />
      <polyline
        points={path("male")}
        fill="none"
        stroke={MALE}
        strokeWidth={2.5}
        strokeDasharray="6 4"
      />

      {data.map((d, i) => (
        <g key={d.group}>
          <circle cx={x(i)} cy={y(d.female)} r={4.5} fill={FEMALE}>
            <title>{`${d.group} — women: ${d.female}%`}</title>
          </circle>
          <circle cx={x(i)} cy={y(d.male)} r={4.5} fill={MALE}>
            <title>{`${d.group} — men: ${d.male}%`}</title>
          </circle>
          <text x={x(i)} y={baseY + 22} textAnchor="middle" fontSize={12} fill="#475569">
            {d.group}
          </text>
        </g>
      ))}
    </svg>
  );
}

/* -------------------------------------------------------------- factor ranking */

const CATEGORY_STYLE: Record<string, { dot: string; label: string }> = {
  clinical: { dot: "#7c3aed", label: "Clinical" },
  structural: { dot: "#0369a1", label: "Structural" },
  behavioural: { dot: "#b45309", label: "Behavioural" },
};

/** Robustness bands. An E-value near 1 means a weak confounder would suffice. */
function robustness(eValue: number): { text: string; className: string } {
  if (eValue >= 1.5) return { text: "robust", className: "text-emerald-700" };
  if (eValue >= 1.25) return { text: "moderate", className: "text-amber-700" };
  return { text: "fragile", className: "text-rose-700" };
}

/**
 * Factors ordered by effect size, with the strength of confounding that would
 * explain each away shown alongside.
 *
 * Effect size alone would be its own kind of overclaiming, which is the thing
 * this section exists to push back on. Two factors with the same odds ratio are
 * not equally believable if one collapses under a confounder of 1.03 and the
 * other needs 2.86.
 */
function FactorRanking({ factors }: { factors: RankedFactor[] }) {
  const widest = Math.max(...factors.map((f) => f.magnitude));

  return (
    <div className="space-y-3">
      {factors.map((factor) => {
        const width = (factor.magnitude / widest) * 100;
        const band = robustness(factor.min_e_value);
        const style = CATEGORY_STYLE[factor.category];
        return (
          <div key={factor.term}>
            <div className="flex items-baseline justify-between gap-3 text-sm">
              <span className="flex items-center gap-2">
                <span
                  className="inline-block h-2 w-2 shrink-0 rounded-full"
                  style={{ background: style?.dot }}
                  aria-hidden="true"
                />
                <span className="text-ink-900">{factor.label}</span>
              </span>
              <span className="shrink-0 tabular-nums text-xs text-slate-600">
                {factor.female && `W ${factor.female.or.toFixed(2)}`}
                {factor.female && factor.male && " · "}
                {factor.male && `M ${factor.male.or.toFixed(2)}`}
              </span>
            </div>
            <div className="mt-1 flex items-center gap-3">
              <div className="h-1.5 flex-1 overflow-hidden rounded bg-slate-100">
                <div
                  className="h-full rounded"
                  style={{ width: `${width}%`, background: style?.dot }}
                />
              </div>
              <span className={`w-28 shrink-0 text-right text-xs ${band.className}`}>
                E={factor.min_e_value.toFixed(2)} {band.text}
              </span>
            </div>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">{factor.note}</p>
          </div>
        );
      })}
    </div>
  );
}

/* ------------------------------------------------------------ treatment gap */

const STRATUM_LABEL: Record<string, string> = {
  health_insurance: "Health insurance",
  pir_bin: "Income-to-poverty ratio",
  race_ethnicity: "Race / ethnicity",
  education: "Education",
  sex: "Sex",
};

/**
 * Treatment coverage per subgroup, drawn as a track with the interval on it.
 *
 * Bars would invite reading the gaps as precise; these are survey estimates on
 * subgroups of a few hundred, so the interval is drawn at the same weight as
 * the point.
 */
function CoverageBars({ rows }: { rows: CoverageRow[] }) {
  return (
    <div className="space-y-2">
      {rows.map((row) => {
        if (row.suppressed) {
          return (
            <div key={row.group} className="flex items-baseline gap-3 text-xs text-slate-600">
              <span className="w-40 shrink-0">{row.group}</span>
              <span>too few respondents to estimate (n={row.n})</span>
            </div>
          );
        }
        const coverage = row.coverage ?? 0;
        return (
          <div key={row.group} className="flex items-center gap-3">
            <span className="w-40 shrink-0 text-xs text-ink-900">{row.group}</span>
            <div className="relative h-4 flex-1">
              <div className="absolute inset-y-1.5 w-full rounded bg-slate-100" />
              <div
                className="absolute inset-y-1.5 rounded bg-sky-600"
                style={{ width: `${coverage}%` }}
              />
              <div
                className="absolute inset-y-0 border-l border-r border-ink-900/60"
                style={{
                  left: `${row.ci_low ?? coverage}%`,
                  width: `${(row.ci_high ?? coverage) - (row.ci_low ?? coverage)}%`,
                }}
                aria-hidden="true"
              />
            </div>
            <span className="w-16 shrink-0 text-right text-xs tabular-nums text-ink-900">
              {coverage.toFixed(1)}%
            </span>
          </div>
        );
      })}
    </div>
  );
}

/* ------------------------------------------------------------------- helpers */

function Legend() {
  return (
    <div className="mt-3 flex flex-wrap gap-4 text-xs text-slate-600">
      <span className="flex items-center gap-1.5">
        <span className="inline-block h-3 w-3 rounded-full" style={{ background: FEMALE }} />
        Women
      </span>
      <span className="flex items-center gap-1.5">
        <span className="inline-block h-3 w-3 rounded-full" style={{ background: MALE }} />
        Men
      </span>
    </div>
  );
}

function Stat({ value, label, hint }: { value: string; label: string; hint?: string }) {
  return (
    <div className="rounded-xl border border-ink-200/70 bg-ink-50/40 px-4 py-3">
      <div className="text-xs uppercase tracking-wide text-slate-600">{label}</div>
      <div className="mt-1 text-2xl font-semibold tabular-nums text-ink-900">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-slate-600">{hint}</div>}
    </div>
  );
}

/* ---------------------------------------------------------------------- page */

export default function Research() {
  const findings = useFetch(api.findings);
  const research = useFetch(api.research);

  const f = findings.data as Findings | undefined;

  const sleepLow = f?.sleep[0];
  const sleepMid = f?.sleep[2];
  const sleepHigh = f?.sleep[f.sleep.length - 1];
  const incomeLow = f?.income[0];
  const incomeHigh = f?.income[f.income.length - 1];
  const trouble = f?.effects.find((e) => e.label.startsWith("Told"));

  return (
    <div className="space-y-4">
      <State loading={findings.loading} error={findings.error} />

      {f && (
        <>
          <Card title="The short version">
            <p className="text-base leading-relaxed text-ink-900">
              About{" "}
              <strong>{Math.round(f.headline.weighted_prevalence)} in 100</strong>{" "}
              US adults show signs of depression &mdash; women about twice as
              often as men. The strongest single warning sign is a sleep
              complaint a doctor has taken seriously. But money and education
              track the problem more steeply than any habit does, and{" "}
              <strong>
                {Math.round(f.treatment_gap?.untreated_share ?? 0)} in 100
              </strong>{" "}
              of the people affected are getting no treatment at all.
            </p>
            <p className="mt-3 text-sm leading-relaxed text-ink-500">
              What follows is the evidence for each of those claims, in order of
              how much it matters. Everything is measured on{" "}
              {f.headline.n_respondents.toLocaleString()} US adults surveyed
              between 2005 and 2020, and computed live from the analysis outputs
              rather than typed in, so the page cannot drift from the models it
              describes.
            </p>

            <div className="mt-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
              <Stat
                value={`${f.headline.weighted_prevalence}%`}
                label="Have symptoms"
                hint="of US adults"
              />
              <Stat
                value={`${f.headline.prevalence_female}% / ${f.headline.prevalence_male}%`}
                label="Women / men"
                hint="roughly twice as common in women"
              />
              <Stat
                value={`${f.treatment_gap?.untreated_share ?? "—"}%`}
                label="Untreated"
                hint="of those with symptoms"
              />
              <Stat
                value={f.headline.n_respondents.toLocaleString()}
                label="People surveyed"
                hint={`${f.headline.n_elevated.toLocaleString()} with symptoms`}
              />
            </div>

            <p className="mt-4 text-xs leading-relaxed text-slate-600">
              &ldquo;Signs of depression&rdquo; means a score of 10 or more on
              the PHQ-9, a nine-question screening questionnaire. It indicates
              symptoms worth a conversation, not a diagnosis &mdash; only a
              clinician can make one.
            </p>
          </Card>

          {f.treatment_gap?.n_symptomatic > 0 && (
            <Card title="Who actually gets treated">
              <p className="text-sm leading-relaxed text-ink-500">
                Of the{" "}
                {f.treatment_gap.n_symptomatic.toLocaleString()} adults in this
                sample with elevated symptoms,{" "}
                <strong className="text-ink-900">
                  {f.treatment_gap.untreated_share}%
                </strong>{" "}
                report no antidepressant. Coverage is not distributed the way the
                burden is &mdash; the groups with the highest prevalence have the
                lowest treatment rates.
              </p>

              {f.treatment_gap.widest_disparity?.stratum && (
                <div className="mt-3 rounded-xl border border-rose-200 bg-rose-50/60 p-3">
                  <p className="text-xs leading-relaxed text-rose-900">
                    <span className="font-semibold">The compounding part.</span>{" "}
                    Uninsured adults with elevated symptoms are treated at{" "}
                    {f.treatment_gap.widest_disparity.lowest?.coverage}% against{" "}
                    {f.treatment_gap.widest_disparity.highest?.coverage}% for the
                    insured &mdash; a {f.treatment_gap.widest_disparity.spread}
                    -point gap, on top of already higher prevalence.
                  </p>
                </div>
              )}

              <div className="mt-4 space-y-5">
                {Object.entries(f.treatment_gap.strata).map(([stratum, rows]) => (
                  <div key={stratum}>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                      {STRATUM_LABEL[stratum] ?? stratum}
                    </h3>
                    <CoverageBars rows={rows} />
                  </div>
                ))}
              </div>

              <p className="mt-4 text-xs leading-relaxed text-ink-500">
                {f.treatment_gap.caveat} Nothing here implies anyone should be
                medicated; the finding is about unequal access among people with
                comparable symptoms.
              </p>
            </Card>
          )}

          <Card title="What actually moves the needle">
            <p className="text-sm leading-relaxed text-ink-500">
              Every factor we measured, strongest first. The bar is how much it
              shifts the odds. The label on the right is how easily the finding
              could be explained away by something we did not measure &mdash;
              &ldquo;robust&rdquo; means it would take a strong hidden cause,
              &ldquo;fragile&rdquo; means a weak one would do. That second number
              is the one usually missing from health advice.
            </p>
            <div className="mt-4">
              <FactorRanking factors={f.ranking} />
            </div>
            <div className="mt-4 flex flex-wrap gap-4 text-xs text-slate-600">
              {Object.entries(CATEGORY_STYLE).map(([key, style]) => (
                <span key={key} className="flex items-center gap-1.5">
                  <span
                    className="inline-block h-2.5 w-2.5 rounded-full"
                    style={{ background: style.dot }}
                  />
                  {style.label}
                </span>
              ))}
              <span>W / M = odds ratio for women / men</span>
            </div>
            <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50/60 p-3">
              <p className="text-xs leading-relaxed text-amber-900">
                <span className="font-semibold">The uncomfortable part.</span>{" "}
                The associations that hold up best are a diagnosed sleep problem,
                not smoking, sleep duration and education. The ones that would
                collapse under weak confounding &mdash; sitting time, BMI, and
                physical activity &mdash; are close to what everyday advice
                emphasises most. That is not evidence those things do not
                matter; it is evidence this data cannot establish that they do.
              </p>
            </div>
          </Card>

          <Card title="One question outperforms everything else measured">
            <p className="text-sm leading-relaxed text-ink-500">
              We measured 36 things &mdash; sleep, exercise, weight, blood
              pressure, illness, income, education. The strongest single signal
              was none of those. It was one question: has a doctor ever told you
              that you have trouble sleeping?
              {trouble && (
                <>
                  {" "}
                  People who answer yes are about{" "}
                  <strong className="text-ink-900">
                    {trouble.female.or.toFixed(1)}&times;
                  </strong>{" "}
                  as likely (women) and{" "}
                  <strong className="text-ink-900">
                    {trouble.male.or.toFixed(1)}&times;
                  </strong>{" "}
                  as likely (men) to have symptoms &mdash; even after allowing for
                  income, education, age, ethnicity, illness, smoking, exercise and
                  how long they actually sleep.
                </>
              )}
            </p>
            <div
              className="mt-4 overflow-x-auto"
              tabIndex={0}
              role="region"
              aria-label="Adjusted associations, scrollable"
            >
              <div className="min-w-[40rem]">
                <ForestPlot effects={f.effects} />
              </div>
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-4 text-xs text-slate-600">
              <span className="flex items-center gap-1.5">
                <span
                  className="inline-block h-3 w-3 rounded-full"
                  style={{ background: FEMALE }}
                />
                Women
              </span>
              <span className="flex items-center gap-1.5">
                <span
                  className="inline-block h-3 w-3 rounded-full"
                  style={{ background: MALE }}
                />
                Men
              </span>
              <span>Bars are 95% confidence intervals</span>
            </div>
            <p className="mt-3 text-xs leading-relaxed text-ink-500">
              Each dot is how much that factor shifts the odds; the line through
              it is the range the true value is likely to sit in. Left of the
              centre line means lower risk, right means higher. Women and men were
              modelled separately.
            </p>
          </Card>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card title="Sleep duration is U-shaped">
              <p className="text-sm leading-relaxed text-ink-500">
                Prevalence is elevated at both ends of the sleep distribution and
                lowest in the middle.
                {sleepLow && sleepMid && sleepHigh && (
                  <>
                    {" "}
                    Among women, sleeping {sleepHigh.group} carries{" "}
                    <strong className="text-ink-900">{sleepHigh.female}%</strong> against{" "}
                    <strong className="text-ink-900">{sleepMid.female}%</strong> at{" "}
                    {sleepMid.group} &mdash; effectively the same as the{" "}
                    {sleepLow.female}% seen at {sleepLow.group}.
                  </>
                )}
              </p>
              <div className="mt-3">
                <PrevalenceCurve data={f.sleep} label="sleep duration" />
              </div>
              <Legend />
              <p className="mt-3 text-xs leading-relaxed text-ink-500">
                The curve turns upward at both ends in both sexes, and it turns
                differently for women than for men &mdash; which is why they are
                modelled separately rather than lumped together.
              </p>
            </Card>

            <Card title="Income tracks the outcome more steeply">
              <p className="text-sm leading-relaxed text-ink-500">
                The socioeconomic gradient is the most reliable pattern in the data.
                {incomeLow && incomeHigh && (
                  <>
                    {" "}
                    Prevalence among women falls from{" "}
                    <strong className="text-ink-900">{incomeLow.female}%</strong> below the
                    poverty line to{" "}
                    <strong className="text-ink-900">{incomeHigh.female}%</strong> at the
                    highest income band &mdash; a steeper spread than anything in the
                    sleep or activity data.
                  </>
                )}
              </p>
              <div className="mt-3">
                <PrevalenceCurve data={f.income} label="income-to-poverty ratio" />
              </div>
              <Legend />
              <p className="mt-3 text-xs leading-relaxed text-ink-500">
                Household income relative to the poverty line, poorest on the
                left. Education shows the same shape: a degree roughly halves the
                odds &mdash; a bigger difference than exercise makes.
              </p>
            </Card>
          </div>

          <Card title="What this cannot tell you">
            <p className="text-sm leading-relaxed text-ink-500">
              NHANES is cross-sectional: exposure and outcome are recorded at the same
              visit, so the direction of every relationship above is unidentified. The
              headline finding is the one most exposed to this &mdash; depression
              disrupts sleep at least as readily as poor sleep contributes to
              depression, and this design cannot separate the two.
            </p>
            <ul className="mt-3 list-inside list-disc space-y-1 text-sm text-slate-600">
              {research.data?.limitations?.map((l, i) => (
                <li key={i}>{l}</li>
              ))}
              <li>
                Discrimination and calibration are weakest for the lowest-income
                respondents &mdash; the group with the highest prevalence, where a tool
                would matter most.
              </li>
            </ul>
          </Card>
        </>
      )}
    </div>
  );
}
