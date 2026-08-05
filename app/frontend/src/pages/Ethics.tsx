import { Card, State, useFetch } from "../components";
import { api } from "../lib/api";

export default function Ethics() {
  const { data, error, loading } = useFetch(api.ethics);
  return (
    <div className="space-y-4">
      <State loading={loading} error={error} />
      {data && (
        <>
          <Card title="Disclaimer">{data.disclaimer}</Card>
          <Card title="Privacy">{data.privacy}</Card>
          <Card title="Potential harms">{data.harms}</Card>
          <Card title="Sources">
            <ul className="list-disc list-inside text-sm text-slate-600 space-y-1">
              {data.sources?.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </Card>
        </>
      )}
    </div>
  );
}
