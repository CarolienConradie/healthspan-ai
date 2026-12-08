import { useState } from "react";
import { Alert, Card, State, useFetch } from "../components";
import { api } from "../lib/api";
import type { ExplorerRecord } from "../lib/types";

const GROUPINGS = [
  "cycle",
  "sex",
  "age_group",
  "race_ethnicity",
  "education",
  "marital_status",
  "pir_bin",
  "sleep_bin",
  "snoring_frequency",
  "snort_stop_breathing_frequency",
  "told_trouble_sleeping",
  "daytime_sleepiness",
  "smoking_status",
  "drinking_frequency",
  "diabetes_status",
  "bmi_bin",
  "condition_count",
] as const;

// What each grouping is called in the dropdown. The keys are the column names
// in the explorer export, which read as code ("pir_bin") rather than English.
const GROUPING_LABELS: Record<(typeof GROUPINGS)[number], string> = {
  cycle: "Survey cycle",
  sex: "Sex",
  age_group: "Age group",
  race_ethnicity: "Race and ethnicity",
  education: "Education",
  marital_status: "Marital status",
  pir_bin: "Household income (poverty ratio)",
  sleep_bin: "Sleep per night",
  snoring_frequency: "Snoring",
  snort_stop_breathing_frequency: "Snorting or stopping breathing in sleep",
  told_trouble_sleeping: "Told a doctor about trouble sleeping",
  daytime_sleepiness: "Daytime sleepiness",
  smoking_status: "Smoking",
  drinking_frequency: "Drinking",
  diabetes_status: "Diabetes",
  bmi_bin: "BMI",
  condition_count: "Number of chronic conditions",
};

const SEX_OPTIONS = [
  { key: "All", label: "All adults" },
  { key: "Female", label: "Women" },
  { key: "Male", label: "Men" },
] as const;

type SexKey = (typeof SEX_OPTIONS)[number]["key"];

const BAR_COLORS: Record<SexKey, string> = {
  All: "bg-ink-300",
  Female: "bg-brand-600",
  Male: "bg-brand-900",
};

export default function Explorer() {
  const { data, error, loading } = useFetch(api.explorer);
  const [grouping, setGrouping] = useState<string>("sleep_bin");
  const [sex, setSex] = useState<SexKey>("All");

  const groupings = sex === "All" ? GROUPINGS : GROUPINGS.filter((g) => g !== "sex");
  const activeGrouping = (groupings as readonly string[]).includes(grouping)
    ? grouping
    : groupings[0];
  const rows = (data ?? []).filter(
    (r: ExplorerRecord) => r.grouping === activeGrouping && r.sex === sex
  );
  const shown = rows.slice(0, 30);
  const maxPrev = Math.max(1, ...rows.map((r) => Number(r.estimate) || 0));

  return (
    <div className="space-y-6">
      <Card
        title="Weighted prevalence explorer"
        eyebrow="NHANES 2005–2023 · survey weights"
      >
        <p className="text-sm leading-relaxed text-ink-500">
          Weighted percentage of respondents with elevated depressive symptoms
          (PHQ-9 &ge; 10) within each group of the selected variable. Because
          women and men are analysed as separate populations, every grouping can
          be viewed overall or restricted to women or men.
        </p>
        <p className="mt-2 text-xs leading-relaxed text-ink-600">
          The 2021-2023 cycle appears as a reference-only surface: its redesigned
          sleep and physical-activity items are not comparable with earlier
          cycles, so it is excluded from the models and headline statistics.
        </p>
        <p className="mt-2 text-xs leading-relaxed text-ink-600">
          The intervals in this table are weighted but not design-based: they
          treat the weighted rows as an independent sample and do not adjust for
          NHANES&rsquo;s clustered, stratified design, so they are about a fifth
          narrower than the design-based intervals used for the headline figures
          (the survey&rsquo;s design effect is 2.6). Read them for comparing
          groups, not as published precision.
        </p>
      </Card>

      <Card title="Explore by group and sex">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-end">
          <div className="flex-1">
            <label className="label" htmlFor="grouping">
              Group by
            </label>
            <select
              id="grouping"
              className="select"
              value={activeGrouping}
              onChange={(e) => setGrouping(e.target.value)}
            >
              {groupings.map((g) => (
                <option key={g} value={g}>
                  {GROUPING_LABELS[g]}
                </option>
              ))}
            </select>
          </div>
          <div>
            <span className="label">Population</span>
            <div className="flex gap-1 rounded-xl bg-ink-100 p-1">
              {SEX_OPTIONS.map((opt) => (
                <button
                  key={opt.key}
                  type="button"
                  onClick={() => setSex(opt.key)}
                  className={`rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                    sex === opt.key
                      ? "bg-white text-ink-900 shadow-sm"
                      : "text-ink-600 hover:text-ink-900"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap gap-3 text-xs text-ink-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-4 rounded-full bg-ink-300" /> All adults
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-4 rounded-full bg-brand-600" /> Women
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-4 rounded-full bg-brand-900" /> Men
          </span>
        </div>

        <State loading={loading} error={error} />
        {!loading && !error && (
          <div
            className="mt-2 overflow-x-auto"
            tabIndex={0}
            role="region"
            aria-label="Weighted prevalence by group, scrollable"
          >
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left">
                  <th scope="col" className="th">Group</th>
                  <th scope="col" className="th">N</th>
                  <th scope="col" className="th">Prevalence %</th>
                  <th scope="col" className="th">95% CI</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((r, i) => {
                  const prev = Number(r.estimate) || 0;
                  // Too few respondents to publish a figure. The row stays so
                  // the group and its denominator are still visible; only the
                  // estimate is withheld.
                  if (r.suppressed) {
                    return (
                      <tr key={`${sex}-${i}`} className="tr-hover">
                        <td className="td font-medium text-ink-800">
                          {String(r.value ?? "overall")}
                        </td>
                        <td className="td tabular-nums text-ink-500">
                          {Number(r.n).toLocaleString()}
                        </td>
                        <td className="td text-ink-500" colSpan={2}>
                          Too few respondents to report
                        </td>
                      </tr>
                    );
                  }
                  return (
                    <tr key={`${sex}-${i}`} className="tr-hover">
                      <td className="td font-medium text-ink-800">
                        {String(r.value ?? "overall")}
                      </td>
                      <td className="td tabular-nums text-ink-500">
                        {Number(r.n).toLocaleString()}
                      </td>
                      <td className="td">
                        <div className="flex items-center gap-2">
                          <div className="h-2 w-28 overflow-hidden rounded-full bg-ink-100">
                            <div
                              className={`h-full rounded-full ${BAR_COLORS[sex]}`}
                              style={{
                                width: `${Math.max(1, (prev / maxPrev) * 100)}%`,
                              }}
                            />
                          </div>
                          <span className="font-semibold tabular-nums text-ink-900">
                            {prev.toFixed(1)}
                          </span>
                        </div>
                      </td>
                      <td className="td tabular-nums text-ink-500">
                        {r.ci_low != null && r.ci_high != null
                          ? `${Number(r.ci_low).toFixed(1)}–${Number(r.ci_high).toFixed(1)}`
                          : "–"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {rows.length > 30 && (
              <p className="mt-2 text-xs text-ink-600">
                Showing first 30 of {rows.length} groups.
              </p>
            )}
            {shown.length === 0 && (
              <Alert kind="info">No data for this grouping and population.</Alert>
            )}
          </div>
        )}
      </Card>
    </div>
  );
}
