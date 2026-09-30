import { useEffect, useState, type ReactNode } from "react";

export function useFetch<T>(fn: () => Promise<T>): {
  data: T | null;
  error: string | null;
  loading: boolean;
} {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fn()
      .then(setData)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return { data, error, loading };
}

export function Card({
  title,
  eyebrow,
  aside,
  children,
  className = "",
}: {
  title?: string;
  eyebrow?: string;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || eyebrow || aside) && (
        <div className="flex items-start justify-between gap-4 px-5 pt-5 sm:px-6 sm:pt-6">
          <div>
            {eyebrow && <p className="eyebrow mb-1">{eyebrow}</p>}
            {title && (
              <h2 className="text-lg font-bold tracking-tight text-ink-900">
                {title}
              </h2>
            )}
          </div>
          {aside}
        </div>
      )}
      <div className="p-5 sm:p-6">{children}</div>
    </section>
  );
}

export function Stat({
  value,
  label,
  sub,
  tone = "brand",
}: {
  value: ReactNode;
  label: string;
  sub?: string;
  tone?: "brand" | "rose" | "ink";
}) {
  const tones = {
    brand: "text-brand-700",
    rose: "text-rose-600",
    ink: "text-ink-900",
  };
  return (
    <div className="card p-5">
      <p className="text-sm font-medium text-ink-500">{label}</p>
      <p className={`mt-1 text-3xl font-bold tabular-nums tracking-tight ${tones[tone]}`}>
        {value}
      </p>
      {sub && <p className="mt-1 text-xs text-ink-600">{sub}</p>}
    </div>
  );
}

export function Alert({
  kind,
  children,
}: {
  kind: "error" | "info" | "warning";
  children: ReactNode;
}) {
  const styles = {
    error: "border-rose-200 bg-rose-50 text-rose-700",
    warning: "border-amber-200 bg-amber-50 text-amber-800",
    info: "border-brand-200 bg-brand-50 text-brand-800",
  };
  return (
    <div
      className={`rounded-xl border px-4 py-3 text-sm leading-relaxed ${styles[kind]}`}
    >
      {children}
    </div>
  );
}

export function State({
  error,
  loading,
}: {
  error: string | null;
  loading: boolean;
}) {
  if (loading) {
    return (
      <div className="flex items-center gap-3 py-6 text-sm text-ink-600">
        <span className="h-4 w-4 animate-spin rounded-full border-2 border-brand-300 border-t-brand-600" />
        Loading&hellip;
      </div>
    );
  }
  if (error) return <Alert kind="error">Failed to load: {error}</Alert>;
  return null;
}

export interface IntervalDatum {
  name: string;
  point: number;
  lo: number;
  hi: number;
  /** Drawn hollow — an estimate the sample is too small to compare. */
  muted?: boolean;
}

/**
 * Point-and-interval (forest) plot, drawn directly as SVG.
 *
 * Recharts' ErrorBar misplaces the whiskers under a vertical-layout scatter,
 * and on both pages that use this the whiskers carry the message — one claims
 * the intervals overlap, the other that they do not. Hand-drawing it keeps the
 * geometry exact and costs less than working around the library.
 */
export function IntervalPlot({
  data,
  domain,
  axisLabel,
  tickFormat = (v: number) => v.toFixed(3),
  accent = "#0ea5e9",
  reference,
}: {
  data: IntervalDatum[];
  domain: [number, number];
  axisLabel: string;
  tickFormat?: (value: number) => string;
  accent?: string;
  /** A vertical line to compare every row against, e.g. a stated target. */
  reference?: { value: number; label: string };
}) {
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
      aria-label={axisLabel}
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
            {tickFormat(t)}
          </text>
        </g>
      ))}

      {reference && (
        <g>
          <line
            x1={x(reference.value)}
            x2={x(reference.value)}
            y1={8}
            y2={data.length * rowHeight}
            stroke="#0f172a"
            strokeWidth={1.2}
          />
          <text
            x={x(reference.value) + 4}
            y={18}
            fontSize={11}
            fill="#0f172a"
          >
            {reference.label}
          </text>
        </g>
      )}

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
            <circle
              cx={x(d.point)}
              cy={y}
              r={6}
              fill={d.muted ? "#ffffff" : accent}
              stroke={accent}
              strokeWidth={d.muted ? 2 : 0}
            />
            <title>{`${d.name}: ${tickFormat(d.point)} (95% CI ${tickFormat(d.lo)}-${tickFormat(d.hi)})`}</title>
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
        {axisLabel}
      </text>
    </svg>
  );
}
