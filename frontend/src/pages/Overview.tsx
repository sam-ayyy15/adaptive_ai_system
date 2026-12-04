import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import Architecture from "../components/Architecture";
import { AlgoSwatch, Card, ErrorBox, Spinner, StatTile, StatusBadge } from "../components/ui";
import { api, type ModelRec, type Run } from "../lib/api";
import { ALGO_COLOR, ALGO_LABEL, num, pct, when } from "../lib/format";

export default function Overview() {
  const ov = useQuery({ queryKey: ["overview"], queryFn: () => api("/overview"), refetchInterval: 5000 });
  const latest: Run | undefined = ov.data?.recent_runs?.[0];
  const latestFull = useQuery({
    queryKey: ["run", latest?.id], enabled: !!latest, queryFn: () => api<Run>(`/runs/${latest!.id}`),
    refetchInterval: (q) => (q.state.data?.status === "running" || q.state.data?.status === "queued" ? 2000 : false),
  });
  if (ov.isLoading) return <Spinner />;
  if (ov.error) return <ErrorBox error={ov.error} />;
  const o = ov.data;
  const hybrid = o.meta_model?.strategies?.hybrid;
  const r = latestFull.data?.result;
  return (
    <div className="space-y-5">
      <header>
        <h1 className="text-xl font-semibold">Technical overview</h1>
        <p className="text-sm text-[var(--text-secondary)]">
          Automated regression pipeline: preprocessing → meta-learning model selection → grid-search tuning → evaluation → risk scoring → model management.
        </p>
      </header>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <StatTile label="Datasets (real data)" value={o.n_datasets} hint="healthcare · finance · energy · tabular" />
        <StatTile label="Pipeline runs" value={o.n_runs} />
        <StatTile label="Versioned models" value={o.n_models} />
        <StatTile label="Meta-knowledge base" value={o.n_kb_datasets} hint={`${o.n_kb_experiments} experiments`} />
        <StatTile label="Model recommender top-1" value={hybrid ? pct(hybrid.top1_accuracy, 0) : "—"}
          hint={hybrid ? `leave-one-family-out, ${o.meta_model.n_instances} datasets (paper rules: ${pct(o.meta_model.strategies.rules_only.top1_accuracy, 0)})` : "build the knowledge base"} />
      </div>
      <div className="grid gap-5 xl:grid-cols-[3fr_2fr]">
        <Card title="Pipeline architecture (Fig. 2)"
          subtitle={latest ? <>Live status of the latest run — <Link className="text-[#1b64be] underline" to={`/runs/${latest.id}`}>{latest.dataset_id}</Link> · {when(latest.created_at)}</> : "No runs yet"}
          actions={latest && <StatusBadge status={latestFull.data?.status ?? latest.status} />}>
          <Architecture stages={latestFull.data?.stages} trained={r?.algorithms ?? latestFull.data?.config?.algorithms ?? []}
            selected={r?.best_algorithm} recommended={r?.recommendation?.recommended} />
        </Card>
        <div className="space-y-5">
          <Card title="Champion models" subtitle="One production model per dataset, chosen by cross-validated MSE">
            {o.champions.length === 0 ? <p className="text-sm text-[var(--text-secondary)]">Train a dataset to create its first champion.</p> : (
              <table className="data tabular">
                <thead><tr><th>Dataset</th><th>Model</th><th>Test R²</th><th>RMSE</th></tr></thead>
                <tbody>
                  {o.champions.map((m: ModelRec) => (
                    <tr key={m.id}>
                      <td><Link className="text-[#1b64be] hover:underline" to={`/datasets/${m.dataset_id}`}>{m.dataset_id}</Link></td>
                      <td><span className="flex items-center gap-1.5"><AlgoSwatch color={ALGO_COLOR[m.algorithm]} />{ALGO_LABEL[m.algorithm]} v{m.version}</span></td>
                      <td>{num(m.test.r2)}</td><td>{num(m.test.rmse)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </Card>
          <Card title="Recent runs">
            <table className="data">
              <thead><tr><th>Dataset</th><th>Status</th><th>Started</th></tr></thead>
              <tbody>
                {o.recent_runs.map((run: Run) => (
                  <tr key={run.id}>
                    <td><Link className="text-[#1b64be] hover:underline" to={`/runs/${run.id}`}>{run.dataset_id}</Link></td>
                    <td><StatusBadge status={run.status} /></td>
                    <td className="text-[var(--text-secondary)]">{when(run.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        </div>
      </div>
    </div>
  );
}
