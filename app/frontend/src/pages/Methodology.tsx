import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";

const SECTIONS: {
  key: "data" | "target" | "features" | "models" | "explainability" | "fairness";
  label: string;
}[] = [
  { key: "data", label: "Data" },
  { key: "target", label: "Outcome" },
  { key: "features", label: "Features" },
  { key: "models", label: "Models" },
  { key: "explainability", label: "Explainability" },
  { key: "fairness", label: "Fairness" },
];

export default function Methodology() {
  const { data, error, loading } = useFetch(api.methodology);
  return (
    <div className="space-y-4">
      <State loading={loading} error={error} />
      {data &&
        SECTIONS.map((s) => (
          <Card key={s.key} title={s.label}>
            <p className="text-sm text-slate-600">{data[s.key]}</p>
          </Card>
        ))}
    </div>
  );
}
