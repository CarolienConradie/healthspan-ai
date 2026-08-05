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
    brand: "text-brand-600",
    rose: "text-rose-600",
    ink: "text-ink-900",
  };
  return (
    <div className="card p-5">
      <p className="text-sm font-medium text-ink-500">{label}</p>
      <p className={`mt-1 text-3xl font-bold tabular-nums tracking-tight ${tones[tone]}`}>
        {value}
      </p>
      {sub && <p className="mt-1 text-xs text-ink-400">{sub}</p>}
    </div>
  );
}

export function Badge({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "brand" | "rose" | "amber" | "neutral";
}) {
  const tones = {
    brand: "bg-brand-50 text-brand-700 ring-brand-200",
    rose: "bg-rose-50 text-rose-700 ring-rose-200",
    amber: "bg-amber-50 text-amber-700 ring-amber-200",
    neutral: "bg-ink-100 text-ink-600 ring-ink-200",
  };
  return (
    <span className={`pill ring-1 ring-inset ${tones[tone]}`}>{children}</span>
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
      <div className="flex items-center gap-3 py-6 text-sm text-ink-400">
        <span className="h-4 w-4 animate-spin rounded-full border-2 border-brand-300 border-t-brand-600" />
        Loading&hellip;
      </div>
    );
  }
  if (error) return <Alert kind="error">Failed to load: {error}</Alert>;
  return null;
}

export function Ring({
  value,
  size = 120,
  stroke = 10,
  color = "#0d9488",
}: {
  value: number;
  size?: number;
  stroke?: number;
  color?: string;
}) {
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const filled = Math.max(0, Math.min(1, value)) * c;
  const high = value >= 0.5;
  const hue = high ? "#e11d48" : color;
  return (
    <div className="relative inline-flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#e2e8f0" strokeWidth={stroke} />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={hue}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${filled} ${c - filled}`}
          className="transition-all duration-700"
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className={`text-2xl font-bold tabular-nums ${high ? "text-rose-600" : "text-brand-700"}`}>
          {(value * 100).toFixed(1)}%
        </span>
      </div>
    </div>
  );
}

export function HBar({
  label,
  value,
  display,
  max,
  tone = "neutral",
}: {
  label: ReactNode;
  value: number;
  display?: string;
  max: number;
  tone?: "positive" | "negative" | "neutral";
}) {
  const width = Math.max(1, Math.min(100, (Math.abs(value) / max) * 100));
  const colors = {
    positive: "bg-brand-500",
    negative: "bg-rose-400",
    neutral: "bg-ink-300",
  };
  return (
    <div className="flex items-center gap-3">
      <div className="w-2/5 truncate text-[13px] text-ink-600">{label}</div>
      <div className="h-2 flex-1 overflow-hidden rounded-full bg-ink-100">
        <div
          className={`h-full rounded-full ${colors[tone]}`}
          style={{ width: `${width}%` }}
        />
      </div>
      <div className="w-12 text-right font-mono text-xs text-ink-500">
        {display ?? value.toFixed(2)}
      </div>
    </div>
  );
}
