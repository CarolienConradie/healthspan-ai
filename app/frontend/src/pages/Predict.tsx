import { useEffect, useState, type FormEvent } from "react";
import { Alert, Card } from "../components";
import { STATIC_DATA, api } from "../lib/api";
import { CATEGORIES, CONDITIONS, type Persona, type PredictResponse } from "../lib/types";
import female from "../model/female.json";
import male from "../model/male.json";
import { toFeatureRow } from "../lib/features";
import { scoreProfile, type ModelSpec } from "../lib/score";

/**
 * The deployed model's own weights, bundled so the page can score a profile
 * without waiting for the API.
 *
 * The API stays the reference implementation and still provides everything that
 * needs a server — the SHAP explanation, the population percentile, the
 * screening cut-off and its costs, the design-based interval. But on a free
 * host it sleeps, and a reader following a link should not meet a minute of
 * cold start before seeing anything. So the probability appears immediately
 * from these weights, and the rest fills in when the API answers.
 *
 * The two paths agree to 1e-16 on 400 held-out profiles and 60 whole profiles;
 * `score.parity.test.ts` and `features.test.ts` fail the build if they stop
 * agreeing. See `src/models/export_web.py`.
 *
 * The static demo (STATIC_DATA) has no API at all, so there the browser score
 * is the whole answer and the page says which parts need the full app.
 */
const LOCAL_MODELS: Record<string, ModelSpec> = {
  Female: female as ModelSpec,
  Male: male as ModelSpec,
};

const NUMERIC: { key: string; label: string; min: number; max: number; step: number }[] = [
  { key: "age_years", label: "Age", min: 20, max: 80, step: 1 },
  { key: "poverty_income_ratio", label: "Income-to-poverty ratio", min: 0, max: 5, step: 0.1 },
  { key: "sleep_hours", label: "Sleep hours/night", min: 1, max: 12, step: 0.5 },
  { key: "sedentary_minutes", label: "Sedentary minutes/day", min: 0, max: 1200, step: 30 },
  { key: "bmi", label: "BMI", min: 10, max: 80, step: 0.5 },
  { key: "waist_circumference", label: "Waist circumference (cm)", min: 40, max: 250, step: 1 },
  { key: "systolic_bp", label: "Systolic BP (mmHg)", min: 60, max: 260, step: 1 },
  { key: "diastolic_bp", label: "Diastolic BP (mmHg)", min: 30, max: 160, step: 1 },
  { key: "drinking_frequency", label: "Drinking frequency (0-10)", min: 0, max: 10, step: 1 },
  { key: "drinks_per_day_when_drinking", label: "Drinks per drinking day", min: 0, max: 30, step: 1 },
];

const DEFAULTS: Record<string, number | string> = {
  age_years: 45,
  sex: "Female",
  race_ethnicity: "Non-Hispanic White",
  education: "College graduate or above",
  marital_status: "Married",
  poverty_income_ratio: 4.0,
  sleep_hours: 7.5,
  told_trouble_sleeping: "No",
  daytime_sleepiness: "Never",
  snoring_frequency: "Never",
  snort_stop_breathing_frequency: "Never",
  sedentary_minutes: 240,
  smoking_status: "Not at all",
  drinking_frequency: 1,
  drinks_per_day_when_drinking: 0,
  diabetes_status: "No",
  bmi: 24,
  waist_circumference: 85,
  systolic_bp: 120,
  diastolic_bp: 80,
};

/**
 * Where a profile sits in the population, drawn as a position on a track.
 *
 * The point of this page is comparison, not a personal number: a bare
 * probability invites the reader to treat it as a verdict, whereas a position
 * among real respondents reads as what it is — a location in a distribution.
 */
// "five of every six" reads better than a percentage, and has to follow the
// model rather than sit in the copy: the ratio moves with the cut-off, which is
// now chosen per sex.
export function missRatio(flagged: number, found: number): string {
  const missed = flagged - found;
  if (flagged <= 0 || found <= 0 || missed <= 0) return "most";
  // How many people are flagged for each one who actually has symptoms: at 374
  // flagged and 80 found that is ~5, so 4 of every 5 flagged are false alarms.
  const perTruePositive = Math.round(flagged / found);
  if (perTruePositive < 2) return `${Math.round((100 * missed) / flagged)}%`;
  return `${perTruePositive - 1} in every ${perTruePositive}`;
}

/**
 * Whether this response carries a design-based interval.
 *
 * The bounds are optional: a deployment without the replicate artifacts still
 * serves a probability (see app/backend/artifacts.OPTIONAL_FILES), so the page
 * has to render both cases. Narrowing here rather than at each use keeps the
 * nullable fields from leaking into the arithmetic.
 */
export function hasInterval(
  result: PredictResponse,
): result is PredictResponse & { probability_lo: number; probability_hi: number } {
  return result.probability_lo != null && result.probability_hi != null;
}

function PercentileBar({ percentile }: { percentile: number }) {
  const clamped = Math.max(0, Math.min(100, percentile));
  return (
    <div className="mt-3">
      <div className="relative h-2 rounded-full bg-gradient-to-r from-emerald-200 via-amber-200 to-rose-300">
        <div
          className="absolute -top-1 h-4 w-1 rounded-full bg-ink-900"
          style={{ left: `calc(${clamped}% - 2px)` }}
          aria-hidden="true"
        />
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-slate-600">
        <span>lowest risk in sample</span>
        <span>median</span>
        <span>highest</span>
      </div>
    </div>
  );
}

// Reader-facing names, keyed by the variable the API reports. Anything not
// listed falls back to its raw name with the underscores spaced out.
const FEATURE_NAMES: Record<string, string> = {
  age_years: "Age",
  sex: "Sex",
  race_ethnicity: "Race / ethnicity",
  education: "Education",
  marital_status: "Marital status",
  poverty_income_ratio: "Income-to-poverty ratio",
  sleep_hours: "Sleep (hours/night)",
  told_trouble_sleeping: "Trouble sleeping (told a doctor)",
  daytime_sleepiness: "Daytime sleepiness",
  snoring_frequency: "Snoring",
  snort_stop_breathing_frequency: "Snorting or stopping breathing",
  sedentary_minutes: "Sitting (minutes/day)",
  pa_any_active: "Physically active",
  pa_total_met_min: "Activity (MET-minutes/week)",
  smoking_status: "Smoking",
  drinking_frequency: "Drinking frequency",
  drinks_per_day_when_drinking: "Drinks per drinking day",
  diabetes_status: "Diabetes",
  bmi: "BMI",
  waist_circumference: "Waist (cm)",
  systolic_bp: "Systolic BP",
  diastolic_bp: "Diastolic BP",
  condition_count: "Chronic conditions (count)",
};

// Yes/no variables, which the model sees as 0/1. Their effect often comes from
// the *absence* — an inactive profile is pushed up by "physically active = 0" —
// so a row that names the variable without the answer reads backwards: a red
// "physically active" bar looks like activity raised the risk, the opposite of
// what the model found. Every row now carries the profile's answer.
function isFlag(feature: string): boolean {
  return (
    feature === "pa_any_active" ||
    (feature.startsWith("condition_") && feature !== "condition_count")
  );
}

export function featureLabel(name: string): string {
  const clean = name.replace(/^(num|bin|cat)__/, "");
  if (FEATURE_NAMES[clean]) return FEATURE_NAMES[clean];
  if (clean.startsWith("condition_")) {
    const condition = clean.slice("condition_".length).replace(/_/g, " ");
    return condition.charAt(0).toUpperCase() + condition.slice(1);
  }
  return clean.replace(/_/g, " ");
}

export function formatAnswer(feature: string, value: number | string | null): string {
  if (value === null || value === "") return "—";
  const clean = feature.replace(/^(num|bin|cat)__/, "");
  if (isFlag(clean)) return Number(value) >= 0.5 ? "Yes" : "No";
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toFixed(1);
  }
  return value;
}

export default function Predict() {
  const [form, setForm] = useState<Record<string, number | string>>({ ...DEFAULTS });
  const [conditions, setConditions] = useState<string[]>([]);
  const [paDays, setPaDays] = useState(3);
  const [paMins, setPaMins] = useState(30);
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [activePersona, setActivePersona] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  // Scored in the browser, shown while the API is still answering (or if it
  // never does). Cleared as soon as the full response lands.
  const [localProbability, setLocalProbability] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.personas().then(setPersonas).catch(() => setPersonas([]));
  }, []);

  // Personas only override the fields they specify; everything else falls back
  // to the population defaults so the form stays a complete, valid profile.
  function applyPersona(persona: Persona) {
    const { conditions: personaConditions, ...fields } = persona.profile;
    const next: Record<string, number | string> = { ...DEFAULTS };
    for (const [key, value] of Object.entries(fields)) {
      if (typeof value === "number" || typeof value === "string") next[key] = value;
    }
    setForm(next);
    setConditions(Array.isArray(personaConditions) ? (personaConditions as string[]) : []);
    setPaDays(Number(persona.profile.pa_vigorous_recreation_days ?? 0));
    setPaMins(Number(persona.profile.pa_vigorous_recreation_minutes ?? 0));
    setActivePersona(persona.id);
    setResult(null);
    setLocalProbability(null);
  }

  const setNum = (key: string) => (e: React.ChangeEvent<HTMLInputElement>) =>
    (setActivePersona(null), setForm((f) => ({ ...f, [key]: Number(e.target.value) })));
  const setCat = (key: string) => (e: React.ChangeEvent<HTMLSelectElement>) =>
    (setActivePersona(null), setForm((f) => ({ ...f, [key]: e.target.value })));

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const profile = {
        ...form,
        conditions,
        pa_vigorous_recreation_days: paDays,
        pa_vigorous_recreation_minutes: paMins,
        pa_moderate_recreation_days: 0,
        pa_moderate_recreation_minutes: 0,
        pa_walk_bicycle_days: 0,
        pa_walk_bicycle_minutes: 0,
        pa_vigorous_work_days: 0,
        pa_vigorous_work_minutes: 0,
        pa_moderate_work_days: 0,
        pa_moderate_work_minutes: 0,
      };
      // Score locally first so the number is on screen immediately, then ask
      // the API for the parts only it can provide.
      try {
        setLocalProbability(
          scoreProfile(toFeatureRow(profile), LOCAL_MODELS[String(form.sex)]),
        );
      } catch {
        // A local scoring failure must not stop the API answering; the page
        // simply waits for the server as it always did.
        setLocalProbability(null);
      }
      // No server to ask: the browser score is the answer, and the panel says
      // what the full app would add.
      if (STATIC_DATA) return;

      const response = await api.predict(profile);
      setResult(response);
      setLocalProbability(null);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <Card title="Build a profile">
        {personas.length > 0 && (
          <div className="mb-4">
            <p className="text-xs text-slate-600 mb-2">
              Start from an example, then change anything you like. These are
              synthetic archetypes built from population distributions, not real
              people — and neither is the profile you build.
            </p>
            <div className="flex flex-wrap gap-2">
              {personas.map((persona) => (
                <button
                  key={persona.id}
                  type="button"
                  title={persona.summary}
                  onClick={() => applyPersona(persona)}
                  className={`text-xs rounded-full border px-3 py-1.5 transition ${
                    activePersona === persona.id
                      ? "border-sky-500 bg-sky-50 text-sky-800"
                      : "border-slate-300 text-slate-700 hover:border-slate-400 hover:bg-slate-50"
                  }`}
                >
                  {persona.label}
                </button>
              ))}
            </div>
          </div>
        )}
        <form onSubmit={submit} className="space-y-3 text-sm">
          <div className="grid grid-cols-2 gap-3">
            {NUMERIC.map((n) => (
              <label key={n.key} className="block">
                <span className="text-slate-600">{n.label}</span>
                <input
                  type="number"
                  className="mt-1 w-full border border-slate-300 rounded px-2 py-1.5"
                  min={n.min}
                  max={n.max}
                  step={n.step}
                  value={form[n.key]}
                  onChange={setNum(n.key)}
                />
              </label>
            ))}
          </div>
          {(Object.keys(CATEGORIES) as (keyof typeof CATEGORIES)[]).map((key) => (
            <label key={key} className="block">
              <span className="text-slate-600">{key.replace(/_/g, " ")}</span>
              <select
                className="mt-1 w-full border border-slate-300 rounded px-2 py-1.5 bg-white"
                value={String(form[key] ?? CATEGORIES[key][0])}
                onChange={setCat(key)}
              >
                {CATEGORIES[key].map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="text-slate-600">Vigorous recreation (days/wk)</span>
              <input
                type="number"
                min={0}
                max={7}
                className="mt-1 w-full border border-slate-300 rounded px-2 py-1.5"
                value={paDays}
                onChange={(e) => setPaDays(Number(e.target.value))}
              />
            </label>
            <label className="block">
              <span className="text-slate-600">Minutes per session</span>
              <input
                type="number"
                min={0}
                max={600}
                className="mt-1 w-full border border-slate-300 rounded px-2 py-1.5"
                value={paMins}
                onChange={(e) => setPaMins(Number(e.target.value))}
              />
            </label>
          </div>
          <fieldset>
            <legend className="text-slate-600 mb-1">Chronic conditions</legend>
            <div className="grid grid-cols-2 gap-1 max-h-40 overflow-y-auto border border-slate-200 rounded p-2">
              {CONDITIONS.map((c) => (
                // The row is the target, not just the box: a 13px default
                // checkbox is well under the 24px minimum, and the label being
                // clickable is what makes the whole line hit-testable.
                <label
                  key={c}
                  className="flex min-h-[24px] cursor-pointer items-center gap-1.5 py-1"
                >
                  <input
                    type="checkbox"
                    className="h-[18px] w-[18px] shrink-0 accent-brand-700"
                    checked={conditions.includes(c)}
                    onChange={(e) =>
                      setConditions((prev) =>
                        e.target.checked ? [...prev, c] : prev.filter((x) => x !== c)
                      )
                    }
                  />
                  <span>{c.replace(/_/g, " ")}</span>
                </label>
              ))}
            </div>
          </fieldset>
          <button
            type="submit"
            disabled={busy}
            className="w-full bg-brand text-white rounded px-4 py-2 font-medium hover:bg-brand-dark disabled:opacity-50"
          >
            {busy ? "Running the model…" : "Run the model on this profile"}
          </button>
        </form>
      </Card>

      <div className="space-y-4">
        <Card title="How the model responds">
          <p className="text-xs text-slate-600 mb-3">
            Build any profile you like and see how the model reacts. This shows
            what it learned from thousands of survey responses &mdash; it is not
            an assessment of a person, and the profile you build is not a
            person.
          </p>
          {error && <Alert kind="error">{error}</Alert>}
          {/* Running the model swaps this panel's contents in place and leaves
              focus on the button, so a screen-reader user got no signal that an
              answer had arrived — on the page whose whole purpose is that
              answer. polite waits for a pause rather than interrupting; the
              status role carries the same meaning for older assistive tech.
              The busy line is announced too, because the request is a network
              round trip and silence in between reads as nothing happening. */}
          <div aria-live="polite" role="status">
            {busy && <p className="sr-only">Running the model on this profile…</p>}
            {result && (
              <p className="sr-only">
                Result ready. This profile scores {result.percentile.toFixed(0)}
                % higher than the survey group used to test the model, at a
                modelled likelihood of {(result.probability * 100).toFixed(1)}%
                {hasInterval(result) &&
                  `, with a design-based range of ${(result.probability_lo * 100).toFixed(1)} to ${(result.probability_hi * 100).toFixed(1)} percent,`}{" "}
                against a median of {(result.population_median * 100).toFixed(1)}
                % for the same sex. This describes a profile you built, not an
                assessment of a person.
              </p>
            )}
          </div>
          {result ? (
            <>
              <div className="rounded-xl border border-ink-200/70 bg-ink-50/40 p-4">
                <p className="text-xs uppercase tracking-wide text-slate-600">
                  Where this profile sits
                </p>
                <p className="mt-1 text-sm text-ink-900">
                  This profile scores higher than{" "}
                  <span className="text-2xl font-semibold tabular-nums">
                    {result.percentile.toFixed(0)}%
                  </span>{" "}
                  of the {form.sex === "Male" ? "men" : "women"} in the survey
                  group used to test the model.
                </p>
                <PercentileBar percentile={result.percentile} />
                <p className="mt-3 text-xs leading-relaxed text-slate-600">
                  The model puts this profile at{" "}
                  <span className="font-mono">
                    {(result.probability * 100).toFixed(1)}%
                    {hasInterval(result) && (
                      <>
                        {" "}
                        ({(result.probability_lo * 100).toFixed(1)}–
                        {(result.probability_hi * 100).toFixed(1)}%)
                      </>
                    )}
                  </span>
                  , against a median of{" "}
                  <span className="font-mono">
                    {(result.population_median * 100).toFixed(1)}%
                  </span>{" "}
                  for the same sex. A percentage on its own is hard to judge,
                  which is why the comparison with real respondents is shown
                  rather than the number by itself.
                </p>
                {hasInterval(result) && (
                  <p className="mt-2 text-xs leading-relaxed text-slate-600">
                    <span className="font-semibold">
                      Why there is a range.
                    </span>{" "}
                    {result.interval_meaning} The bounds come from refitting the
                    model on {result.interval_replicates} resamples of the
                    survey's own sampling units.
                  </p>
                )}
              </div>

              <div className="mt-3 rounded-xl border border-amber-200 bg-amber-50/60 p-3">
                <p className="text-xs leading-relaxed text-amber-900">
                  <span className="font-semibold">What this number is not.</span>{" "}
                  If the model flagged everyone it scored above{" "}
                  <span className="font-mono">
                    {(result.screening_threshold * 100).toFixed(1)}%
                  </span>
                  , it would flag about{" "}
                  <span className="font-mono">
                    {result.flagged_per_1000.toFixed(0)}
                  </span>{" "}
                  people in every 1,000 and find only{" "}
                  <span className="font-mono">
                    {result.found_per_1000.toFixed(0)}
                  </span>{" "}
                  who actually have symptoms. Around{" "}
                  {missRatio(result.flagged_per_1000, result.found_per_1000)} of
                  the people it flags do not. It is not a test, and it cannot
                  tell you anything about an individual.
                </p>
              </div>

              <Alert kind="info">
                <span className="font-medium">Disclaimer: </span>
                {result.disclaimer}
              </Alert>
            </>
          ) : localProbability !== null ? (
            <div className="rounded-xl border border-ink-200/70 bg-ink-50/40 p-4">
              <p className="text-xs uppercase tracking-wide text-slate-600">
                Scored in your browser
              </p>
              <p className="mt-1 text-sm text-ink-900">
                The model puts this profile at{" "}
                <span className="text-2xl font-semibold tabular-nums">
                  {(localProbability * 100).toFixed(1)}%
                </span>
                .
              </p>
              <p className="mt-3 text-xs leading-relaxed text-slate-600">
                This number came from the deployed model&rsquo;s own weights,
                running locally — it is the same arithmetic the API does, and
                the two are tested to agree to 1e-10.{" "}
                {STATIC_DATA ? (
                  <>
                    This is the static demo, which has no server, so the SHAP
                    explanation, population percentile, screening cut-off and
                    design-based interval are not shown here. Running the full
                    app from the repository adds them.
                  </>
                ) : busy ? (
                  <>
                    Fetching the explanation, the population comparison and the
                    uncertainty interval from the API, which may be waking from
                    sleep on its free tier.
                  </>
                ) : (
                  <>
                    The API did not answer, so the SHAP explanation, population
                    percentile and design-based interval are unavailable.
                  </>
                )}
              </p>
            </div>
          ) : (
            <p className="text-sm text-slate-600">
              Pick an example profile above, or edit any field, then run the
              model to see which factors drive its output.
            </p>
          )}
        </Card>

        {result && (
          <Card title="Which factors moved the output">
            <p className="text-xs text-slate-600 mb-2">
              This is the part worth reading. Each bar is how much one answer
              pushed the model&rsquo;s output up (red) or down (green), and how
              far. Change an answer on the left and watch the bars move &mdash;
              that is the model&rsquo;s reasoning, not a verdict about anyone.
            </p>
            <div className="space-y-2">
              {result.explanation.slice(0, 12).map((item, i) => {
                const mag = Math.abs(item.contribution);
                const max = Math.max(
                  0.3,
                  ...result.explanation.map((x) => Math.abs(x.contribution))
                );
                const width = Math.min(100, (mag / max) * 100);
                return (
                  <div key={i}>
                    <div className="flex justify-between text-xs text-slate-600">
                      <span>
                        {featureLabel(item.feature)}:{" "}
                        <span className="font-medium text-ink-900">
                          {formatAnswer(item.feature, item.value)}
                        </span>
                      </span>
                      <span className="font-mono">
                        {item.contribution > 0 ? "+" : ""}
                        {item.contribution.toFixed(2)}
                      </span>
                    </div>
                    <div className="h-1.5 bg-slate-100 rounded overflow-hidden">
                      <div
                        className={`h-full rounded ${
                          item.contribution >= 0 ? "bg-red-400" : "bg-green-500"
                        }`}
                        style={{ width: `${width}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}
