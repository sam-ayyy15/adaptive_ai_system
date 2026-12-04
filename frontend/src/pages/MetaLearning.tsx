import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Database, Hammer, RefreshCw } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { HBars } from "../components/charts";
import { AlgoSwatch, Card, ErrorBox, ProgressBar, Spinner, StatTile, StatusBadge } from "../components/ui";
import { api, post, type Run } from "../lib/api";
import { ALGO_COLOR, ALGO_LABEL, ALGO_ORDER, num, pct, when } from "../lib/format";

const RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];
function heat(r2: number | null) {
  if (r2 === null || r2 === undefined) return { background: "transparent", color: "var(--text-secondary)" };
  const i = Math.round(Math.min(1, Math.max(0, r2)) * (RAMP.length - 1));
  return { background: RAMP[i], color: i >= 6 ? "#fff" : "var(--text-primary)" };
}

const STRATEGY_LABEL: Record<string, string> = {
  hybrid: "Smart Adaptive Module (as deployed)", meta_model: "Meta-model only", paper_blend: "Meta-model + paper rules (70/30 blend)",
  rules_only: "Paper rules only",
  always_random_forest: "Always Random Forest", always_gradient_boosting: "Always Gradient Boosting", always_elastic_net: "Always ElasticNet",
};

function Box({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="rounded-lg border border-gray-200 bg-white px-3 py-2 text-xs shadow-sm"><div className="font-semibold">{title}</div>{children && <div className="mt-0.5 text-[var(--text-secondary)]">{children}</div>}</div>;
}

function MetaEngine({ nDatasets, nExp, nInst }: { nDatasets: number; nExp: number; nInst: number }) {
  const A = <ArrowRight size={14} className="shrink-0 text-gray-400" />;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Box title="Datasets"><Database size={12} className="inline" /> {nDatasets} real datasets</Box>{A}
      <div className="space-y-1.5"><Box title="Calculate meta-features">24 per dataset</Box><Box title="ML experiments">{nExp} algorithm × config runs</Box></div>{A}
      <Box title="Meta-dataset">{nInst} labelled instances</Box>{A}
      <Box title="Meta-model">Random Forest classifier</Box>{A}
      <Box title="Meta-knowledge base">pipelines & meta-features · meta-datasets · performance results</Box>{A}
      <Box title="Suggestion engine">meta-model ranking · rules explain & break ties</Box>
    </div>
  );
}

export default function MetaLearning() {
  const qc = useQueryClient();
  const kb = useQuery({ queryKey: ["meta-kb"], queryFn: () => api("/meta/kb") });
  const mm = useQuery({ queryKey: ["meta-model"], queryFn: () => api("/meta/model") });
  const jobs = useQuery({
    queryKey: ["kb-jobs"], queryFn: async () => [...await api<Run[]>("/runs?kind=kb_build&limit=3"), ...await api<Run[]>("/runs?kind=meta_retrain&limit=3")]
      .sort((a, b) => b.created_at.localeCompare(a.created_at)),
    refetchInterval: (q) => (q.state.data?.some((r) => r.status === "running" || r.status === "queued") ? 2000 : 10000),
  });
  const active = jobs.data?.find((r) => r.status === "running" || r.status === "queued");
  const build = useMutation({ mutationFn: (force: boolean) => post("/meta/build", { force }), onSuccess: () => qc.invalidateQueries({ queryKey: ["kb-jobs"] }) });
  const retrain = useMutation({ mutationFn: () => post("/meta/retrain"), onSuccess: () => qc.invalidateQueries({ queryKey: ["kb-jobs"] }) });
  if (kb.isLoading || mm.isLoading) return <Spinner />;
  if (kb.error) return <ErrorBox error={kb.error} />;
  const table: any[] = kb.data.meta_dataset;
  const ev = mm.data?.evaluation;
  const strategies = ev ? Object.entries(ev.strategies as Record<string, any>) : [];
  const counts = ev?.best_counts ?? {};
  const failed = kb.data.datasets.filter((d: any) => d.status === "failed");
  return (
    <div className="space-y-5">
      <header className="flex items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold">Meta-learning (Fig. 3 meta-engine)</h1>
          <p className="text-sm text-[var(--text-secondary)]">The Smart Adaptive Module learns which regression algorithm wins from experiments on real datasets, then recommends one for new data.</p>
        </div>
        <div className="flex gap-2">
          <button className="btn" disabled={!!active || build.isPending} onClick={() => build.mutate(false)}><Hammer size={14} /> Build / extend knowledge base</button>
          <button className="btn" disabled={!!active || retrain.isPending} onClick={() => retrain.mutate()}><RefreshCw size={14} /> Retrain meta-model</button>
        </div>
      </header>
      {active && (
        <Card title={`${active.kind === "kb_build" ? "Knowledge-base build" : "Meta-model retraining"} in progress`} actions={<StatusBadge status={active.status} />}>
          <ProgressBar value={active.progress} /><p className="mt-2 text-sm">{active.stage} — {active.message}</p>
        </Card>
      )}
      <Card title="Meta-engine"><MetaEngine nDatasets={kb.data.datasets.filter((d: any) => d.status === "done").length} nExp={kb.data.n_experiments} nInst={table.length} /></Card>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Meta-instances" value={table.length} hint={mm.data?.latest ? `meta-model trained ${when(mm.data.latest.created_at)}` : "no meta-model yet"} />
        <StatTile label="Smart Adaptive Module top-1" value={ev ? pct(ev.strategies.hybrid.top1_accuracy, 0) : "—"}
          hint={ev?.strategies.hybrid.top2_accuracy != null ? `best model in its top 2: ${pct(ev.strategies.hybrid.top2_accuracy, 0)}` : "leave-one-family-out"} />
        <StatTile label="Mean R² regret" value={ev ? num(ev.strategies.hybrid.mean_regret_r2, 3) : "—"}
          hint={ev ? `always Gradient Boosting: ${num(ev.strategies.always_gradient_boosting.mean_regret_r2, 3)}` : "R²(best) − R²(chosen)"} />
        <StatTile label="Paper rules only: top-1" value={ev ? pct(ev.strategies.rules_only.top1_accuracy, 0) : "—"}
          hint={ev ? `mean regret ${num(ev.strategies.rules_only.mean_regret_r2, 3)}` : "paper rules without learning"} />
      </div>
      {ev && (
        <div className="grid gap-4 xl:grid-cols-2">
          <Card title="Model-selection strategies: leave-one-family-out evaluation"
            subtitle={`Each of the ${ev.n_datasets} datasets is held out together with its near-duplicates (e.g. all 11 ILINet series, all 8 volatility series), so ${ev.n_families ?? "the"} independent families are tested. The meta-model is retrained without them and its pick is compared with the true best algorithm.`}>
            <table className="data tabular">
              <thead><tr><th>Strategy</th><th>Top-1 accuracy</th><th>Mean regret (R²)</th><th>Median regret</th></tr></thead>
              <tbody>{strategies.map(([k, v]) => (
                <tr key={k} className={k === "hybrid" ? "font-semibold" : ""}><td>{STRATEGY_LABEL[k] ?? k}</td><td>{pct(v.top1_accuracy, 1)}</td><td>{num(v.mean_regret_r2, 3)}</td><td>{num(v.median_regret_r2, 3)}</td></tr>
              ))}</tbody>
            </table>
            <div className="mt-3"><HBars format={(v) => v.toFixed(3)} items={strategies.map(([k, v]) => ({ label: STRATEGY_LABEL[k] ?? k, value: v.mean_regret_r2 }))} /></div>
            <p className="text-center text-xs text-[var(--text-secondary)]">Mean R² regret — lower is better</p>
            <p className="mt-3 rounded-lg bg-[#f6f7f9] p-2.5 text-xs leading-relaxed text-[var(--text-secondary)]">
              <b className="text-[var(--text-primary)]">Reading this honestly:</b> the paper's rules alone rarely pick the best algorithm, and blending
              them into the meta-model lowers accuracy, so the deployed module uses the rules only to explain and break ties.
              With this many independent dataset families the learned meta-model performs about as well as always choosing
              Gradient Boosting, the strongest single default; it does not yet beat it. Because every pipeline run trains all
              eligible models and selects by cross-validation, a wrong recommendation never changes the deployed model.
              {ev.ungrouped_strategies && <> Without grouping near-duplicates (plain leave-one-dataset-out) the module would appear to reach {pct(ev.ungrouped_strategies.hybrid.top1_accuracy, 0)} top-1: an optimistic, leaky estimate.</>}
            </p>
          </Card>
          <div className="space-y-4">
            <Card title="Which algorithm wins how often" subtitle="Best hold-out R² per meta-instance">
              <HBars format={(v) => v.toFixed(0)} items={ALGO_ORDER.map((a) => ({ label: ALGO_LABEL[a], value: counts[a] ?? 0, color: ALGO_COLOR[a] }))} />
            </Card>
            <Card title="Meta-feature importance" subtitle="What the meta-model relies on">
              <HBars items={(mm.data.latest?.evaluation?.feature_importance ?? ev.feature_importance ?? []).slice(0, 10).map((f: any) => ({ label: f.feature, value: f.importance }))} />
            </Card>
          </div>
        </div>
      )}
      <Card title="Meta-knowledge base — hold-out R² of every algorithm on every dataset" subtitle="Cell shade = R² (sequential blue, darker is better; R² ≤ 0 shown at the lightest step). Bold = best algorithm.">
        <div className="max-h-[560px] overflow-auto">
          <table className="data tabular">
            <thead className="sticky top-0 bg-white"><tr><th>Dataset</th><th>Domain</th><th>Rows</th>{ALGO_ORDER.map((a) => <th key={a}><span className="flex items-center gap-1"><AlgoSwatch color={ALGO_COLOR[a]} />{ALGO_LABEL[a]}</span></th>)}</tr></thead>
            <tbody>{table.map((r) => (
              <tr key={r.dataset_id}>
                <td className="max-w-64 truncate" title={r.name}>{r.dataset_id.startsWith("openml_") ? r.name : <Link className="text-[#1b64be] hover:underline" to={`/datasets/${r.dataset_id}`}>{r.name}</Link>}</td>
                <td className="text-xs text-[var(--text-secondary)]">{r.domain}</td><td>{r.n_rows?.toLocaleString()}</td>
                {ALGO_ORDER.map((a) => <td key={a} style={heat(r.r2[a])} className={r.best === a ? "font-bold" : ""}>{r.r2[a] === null || r.r2[a] === undefined ? "n/a" : num(r.r2[a], 3)}</td>)}
              </tr>
            ))}</tbody>
          </table>
        </div>
        {failed.length > 0 && <p className="mt-2 text-xs text-[var(--text-secondary)]">Failed: {failed.map((d: any) => `${d.dataset_id} (${d.error})`).join("; ")}</p>}
      </Card>
    </div>
  );
}
