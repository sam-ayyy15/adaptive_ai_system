import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Card, ErrorBox, ProgressBar, Spinner, StatusBadge } from "../components/ui";
import { api, type Run } from "../lib/api";
import { ALGO_LABEL, duration, when } from "../lib/format";

export default function Runs() {
  const q = useQuery({ queryKey: ["runs"], queryFn: () => api<Run[]>("/runs?limit=200"), refetchInterval: 3000 });
  if (q.isLoading) return <Spinner />;
  if (q.error) return <ErrorBox error={q.error} />;
  return (
    <div className="space-y-4">
      <header>
        <h1 className="text-xl font-semibold">Pipeline runs & jobs</h1>
        <p className="text-sm text-[var(--text-secondary)]">Every execution is recorded: configuration, per-stage status, models produced and outcome.</p>
      </header>
      <Card>
        <table className="data">
          <thead><tr><th>Run</th><th>Type</th><th>Dataset</th><th>Models</th><th>Status</th><th>Progress</th><th>Started</th><th>Duration</th></tr></thead>
          <tbody>{q.data!.map((r) => (
            <tr key={r.id}>
              <td><Link className="font-mono text-xs text-[#1b64be] hover:underline" to={`/runs/${r.id}`}>{r.id}</Link></td>
              <td className="text-xs">{r.kind.replace("_", " ")}</td>
              <td>{r.dataset_id ? <Link className="hover:underline" to={`/datasets/${r.dataset_id}`}>{r.dataset_id}</Link> : "—"}</td>
              <td className="max-w-64 truncate text-xs">{Array.isArray(r.config?.algorithms) ? r.config.algorithms.map((a: string) => ALGO_LABEL[a] ?? a).join(", ") : r.config?.algorithms ?? ""}</td>
              <td><StatusBadge status={r.status} /></td>
              <td className="w-40">{r.status === "running" ? <ProgressBar value={r.progress} /> : null}</td>
              <td className="text-xs text-[var(--text-secondary)]">{when(r.created_at)}</td>
              <td className="tabular text-xs">{duration(r.started_at, r.finished_at)}</td>
            </tr>
          ))}</tbody>
        </table>
      </Card>
    </div>
  );
}
