import { useMemo, useState } from "react";
import {
  Card,
  IntervalPlot,
  State,
  useFetch,
  type IntervalDatum,
} from "../components";
import { api } from "../lib/api";
import type { FairnessRow } from "../lib/types";

/** Income bands in income order; "<1.0" sorts last as a string. */
const INCOME_ORDER = ["<1.0", "1.0-1.99", "2.0-2.99", "3.0-3.99", ">=4.0"];

const SEXES = ["Female", "Male"] as const;

function pct(value: number | null | undefined): string {
  return value == null || Number.isNaN(value)
    ? "-"
    : `${(Number(value) * 100).toFixed(0)}%`;
}

function num(value: number | null | undefined, digits = 3): string {
  return value == null || Number.isNaN(Number(value))
    ? "-"
    : Number(value).toFixed(digits);
}

function interval(row: FairnessRow): string {
  if (row.sensitivity_lo == null || row.sensitivity_hi == null) return "-";
  return `${num(row.sensitivity, 2)} [${num(row.sensitivity_lo, 2)}–${num(
    row.sensitivity_hi,
    2,
  )}]`;
}

function orderIncome(rows: FairnessRow[]): FairnessRow[] {
  return [...rows].sort(
    (a, b) =>
      INCOME_ORDER.indexOf(String(a.value)) -
      INCOME_ORDER.indexOf(String(b.value)),
  );
}

/**
 * Whether the widest sensitivity gap in a set of rows survives its own
 * intervals. Stated in the UI rather than asserted in prose, because a gap
 * whose intervals overlap is not a finding.
 */
export function gapIsReal(rows: FairnessRow[]): boolean {
  const usable = rows.filter(
    (r) => !r.warning && r.sensitivity_lo != null && r.sensitivity_hi != null,
  );
  if (usable.length < 2) return false;
  const lowest = usable.reduce((a, b) => (a.sensitivity <= b.sensitivity ? a : b));
  const highest = usable.reduce((a, b) => (a.sensitivity >= b.sensitivity ? a : b));
  return Number(lowest.sensitivity_hi) < Number(highest.sensitivity_lo);
}

export default function Fairness() {
  const { data, error, loading } = useFetch(api.fairness);
  const [sex, setSex] = useState<(typeof SEXES)[number]>("Female");

  const income = useMemo(
    () =>
      orderIncome(
        (data ?? []).filter(
          (r) => r.subgroup === "income_group" && r.model === sex,
        ),
      ),
    [data, sex],
  );

  const plotData: IntervalDatum[] = income
    .filter((r) => r.sensitivity_lo != null && r.sensitivity_hi != null)
    .map((r) => ({
      name: `PIR ${r.value}`,
      point: Number(r.sensitivity),
      lo: Number(r.sensitivity_lo),
      hi: Number(r.sensitivity_hi),
      muted: Boolean(r.warning),
    }));

  const threshold = income[0]?.threshold;
  const real = gapIsReal(income);

  return (
    <div className="space-y-4">
      <Card
        title="What the shipped screening cut-off does"
        eyebrow="The finding that threshold-free metrics hide"
      >
        <p className="text-sm text-ink-600 mb-4">
          This model does not output a ranking — it outputs a flag, at a cut-off
          chosen per sex for an 80% sensitivity target. A single cut-off applied
          to a calibrated score necessarily catches more of a higher-prevalence
          group, so who the tool actually detects depends on income. ROC-AUC and
          Brier cannot show this, because both average over every threshold
          except the one that ships.
        </p>

        <div
          className="inline-flex rounded-lg border border-ink-200 p-0.5 mb-4"
          role="group"
          aria-label="Choose which sex-specific model to show"
        >
          {SEXES.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setSex(s)}
              aria-pressed={sex === s}
              className={`px-3 py-1.5 text-sm rounded-md ${
                sex === s
                  ? "bg-brand-600 text-white font-medium"
                  : "text-ink-700 hover:bg-ink-50"
              }`}
            >
              {s}
            </button>
          ))}
        </div>

        <State loading={loading} error={error} />

        {data && plotData.length > 0 && (
          <>
            <IntervalPlot
              data={plotData}
              domain={[0, 1]}
              axisLabel={`Share of ${sex.toLowerCase()} cases the cut-off detects (sensitivity, 95% CI)`}
              tickFormat={(v) => v.toFixed(2)}
              accent="#0d9488"
              reference={{ value: 0.8, label: "80% target" }}
            />
            <p className="text-sm text-ink-600 mt-3">
              {real ? (
                <>
                  The intervals of the best- and worst-detected bands do not
                  overlap, so this gap is real rather than sampling noise.
                </>
              ) : (
                <>
                  The intervals of the best- and worst-detected bands overlap, so
                  this spread is not established beyond sampling noise.
                </>
              )}{" "}
              {threshold != null && (
                <>Evaluated at the deployed cut-off of {num(threshold, 3)}.</>
              )}{" "}
              Hollow markers are subgroups too small to compare.
            </p>
          </>
        )}

        {data && income.length > 0 && (
          <div
            className="overflow-x-auto mt-5"
            tabIndex={0}
            role="region"
            aria-label={`Income bands for the ${sex} model at the deployed cut-off, scrollable`}
          >
            <table className="w-full text-sm">
              <caption className="sr-only">
                Brier score, calibration-in-the-large and detection rate by
                income band for the {sex} model
              </caption>
              <thead>
                <tr className="text-left text-ink-600 border-b">
                  <th scope="col" className="py-2 pr-4">Income (PIR)</th>
                  <th scope="col" className="py-2 pr-4">N</th>
                  <th scope="col" className="py-2 pr-4">Prevalence</th>
                  <th scope="col" className="py-2 pr-4">Brier</th>
                  <th scope="col" className="py-2 pr-4">O/E</th>
                  <th scope="col" className="py-2 pr-4">Detected</th>
                  <th scope="col" className="py-2 pr-4">Flagged</th>
                </tr>
              </thead>
              <tbody>
                {income.map((r) => (
                  <tr key={String(r.value)} className="border-b border-ink-100">
                    <th scope="row" className="py-2 pr-4 font-normal text-left">
                      {String(r.value)} {r.warning ? "⚠" : ""}
                    </th>
                    <td className="py-2 pr-4">{r.n}</td>
                    <td className="py-2 pr-4">{pct(r.observed_rate)}</td>
                    <td className="py-2 pr-4">{num(r.brier)}</td>
                    <td className="py-2 pr-4">{num(r.oe_ratio, 2)}</td>
                    <td className="py-2 pr-4">{interval(r)}</td>
                    <td className="py-2 pr-4">{pct(r.flagged_rate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <p className="text-sm text-ink-600 mt-4">
          <strong>Why Brier is the wrong column to rank by.</strong> Brier falls
          with income here, but so does prevalence, and Brier is bounded by the
          base rate — a perfectly calibrated model still scores a
          higher-prevalence group worse. O/E (observed over expected cases) is
          prevalence-invariant and shows no such trend. An earlier version of
          this project read the Brier column as a calibration gap; that reading
          was largely a restatement of the prevalence gradient.
        </p>
        <p className="text-sm text-ink-600 mt-3">
          No single cut-off removes the detection gap. Equalising it requires
          different cut-offs per group, which raises the flag rate and lowers
          precision where detection is currently lowest — the calibration versus
          equal-opportunity trade-off. This is one of the reasons this tool is
          not for individual use.
        </p>
      </Card>

      <Card title="Every subgroup, both ways of measuring">
        <p className="text-sm text-ink-600 mb-3">
          Held-out test performance of the deployed (calibrated logistic) models;
          each sex is scored with its own model. A subgroup is flagged (⚠) as too
          small to interpret when n &lt; 100 or fewer than 20 positive cases.
          ROC-AUC, PR-AUC and Brier are unweighted; calibration and cut-off
          columns are survey-weighted, matching how the cut-off was selected.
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
                <tr className="text-left text-ink-600 border-b">
                  <th scope="col" className="py-2 pr-4">Model</th>
                  <th scope="col" className="py-2 pr-4">Subgroup</th>
                  <th scope="col" className="py-2 pr-4">Value</th>
                  <th scope="col" className="py-2 pr-4">N</th>
                  <th scope="col" className="py-2 pr-4">Positives</th>
                  <th scope="col" className="py-2 pr-4">ROC-AUC</th>
                  <th scope="col" className="py-2 pr-4">PR-AUC</th>
                  <th scope="col" className="py-2 pr-4">Brier</th>
                  <th scope="col" className="py-2 pr-4">O/E</th>
                  <th scope="col" className="py-2 pr-4">Detected</th>
                  <th scope="col" className="py-2 pr-4">Flagged</th>
                  <th scope="col" className="py-2 pr-4">Flag</th>
                </tr>
              </thead>
              <tbody>
                {data.map((r, i) => (
                  <tr key={i} className="border-b border-ink-100">
                    <td className="py-2 pr-4">{r.model}</td>
                    <td className="py-2 pr-4">{r.subgroup}</td>
                    <td className="py-2 pr-4">{String(r.value)}</td>
                    <td className="py-2 pr-4">{r.n}</td>
                    <td className="py-2 pr-4">{r.n_positive}</td>
                    <td className="py-2 pr-4">{num(r.roc_auc)}</td>
                    <td className="py-2 pr-4">{num(r.pr_auc)}</td>
                    <td className="py-2 pr-4">{num(r.brier)}</td>
                    <td className="py-2 pr-4">{num(r.oe_ratio, 2)}</td>
                    <td className="py-2 pr-4">{interval(r)}</td>
                    <td className="py-2 pr-4">{pct(r.flagged_rate)}</td>
                    <td className="py-2 pr-4">{r.warning ? "⚠" : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
