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
