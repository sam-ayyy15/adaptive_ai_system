import { useQuery } from "@tanstack/react-query";
import { Crown, Sparkles } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import Architecture from "../components/Architecture";
import { HBars, LossCurve, PredVsActual, TreeSpread } from "../components/charts";
import RiskGauge from "../components/RiskGauge";
import { AlgoSwatch, Badge, Card, ErrorBox, GradeBadge, KV, ProgressBar, Spinner, StatusBadge, Term } from "../components/ui";
import { useMode } from "../lib/mode";
import { ALGO_PLAIN, explained, gradeOf, GRADE_INFO } from "../lib/plain";
import { api, type ModelRec, type Run } from "../lib/api";
import { ALGO_COLOR, ALGO_LABEL, duration, num, when } from "../lib/format";

function EnsembleView({ modelId }: { modelId: string }) {
  const [row, setRow] = useState(0);
  const q = useQuery({ queryKey: ["rf-explain", modelId, row], queryFn: () => api(`/models/${modelId}/rf-explain?row=${row}`) });
  return (
    <Card title="Ensemble framework (Fig. 1): bootstrap samples → tree predictions → averaging"
      subtitle="Each Random Forest tree is fit on a bootstrap sample; the final prediction is the average of all tree predictions.">
      <div className="mb-2 flex items-center gap-2 text-sm">Hold-out example
        <input type="range" min={0} max={(q.data?.n_rows ?? 1) - 1} value={row} onChange={(e) => setRow(Number(e.target.value))} className="w-64" />
        <span className="tabular text-xs text-[var(--text-secondary)]">#{row} {q.data?.x_label && `(${String(q.data.x_label).slice(0, 10)})`}</span>
      </div>
      {q.isLoading ? <Spinner /> : q.error ? <ErrorBox error={q.error} /> : (
        <div className="grid gap-4 lg:grid-cols-[3fr_1fr]">
          <TreeSpread preds={q.data.tree_predictions} average={q.data.average} actual={q.data.actual} />
          <KV items={[
            ["Trees (bootstrap models)", q.data.n_estimators], ["Averaged prediction", num(q.data.average)],
            ["Actual value", num(q.data.actual)], ["Tree spread (5–95%)", `${num(q.data.spread.p5)} – ${num(q.data.spread.p95)}`],
            ["Std. of tree predictions", num(q.data.spread.std)],
          ]} />
        </div>
      )}
    </Card>
  );
}

function ModelPanel({ modelId, temporal }: { modelId: string; temporal: boolean }) {
  const q = useQuery({ queryKey: ["model", modelId], queryFn: () => api<ModelRec>(`/models/${modelId}`) });
  if (q.isLoading) return <Spinner />;
  if (q.error) return <ErrorBox error={q.error} />;
  const m = q.data!, ex = m.extra;
  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-[3fr_2fr]">
        <Card title={`${ALGO_LABEL[m.algorithm]} v${m.version} — hold-out predictions`}
          subtitle={`${ex.predictions.actual.length} test samples · ${temporal ? "chronological hold-out (last 20%)" : "random 20% hold-out"}`}>
          <PredVsActual x={ex.predictions.x} actual={ex.predictions.actual} predicted={ex.predictions.predicted} color={ALGO_COLOR[m.algorithm]} temporal={temporal} />
        </Card>
        <Card title="Evaluation metrics" subtitle="Cross-validated on training folds vs. hold-out test">
          <table className="data tabular">
            <thead><tr><th>Metric</th><th>CV (train)</th><th>Hold-out test</th></tr></thead>
            <tbody>
              <tr><td>MSE</td><td>{num(m.cv.mse)}</td><td>{num(m.test.mse)}</td></tr>
              <tr><td>RMSE</td><td>{num(Math.sqrt(m.cv.mse))}</td><td>{num(m.test.rmse)}</td></tr>
              <tr><td>MAE</td><td>{num(m.cv.mae)}</td><td>{num(m.test.mae)}</td></tr>
              <tr><td>R²</td><td>{num(m.cv.r2)}</td><td>{num(m.test.r2)}</td></tr>
            </tbody>
          </table>
          <div className="mt-3 text-xs text-[var(--text-secondary)]">Best hyperparameters: {Object.entries(m.params).map(([k, v]) => `${k}=${v}`).join(", ")}</div>
          {m.is_champion ? <div className="mt-2"><Badge tone="good"><Crown size={11} /> current champion</Badge></div> : null}
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Hyperparameter tuning — Grid Search with cross-validation"
          subtitle={`${ex.n_candidates} configurations × ${ex.n_folds} folds (${temporal ? "TimeSeriesSplit" : "KFold"}), ranked by CV MSE`}>
          <div className="max-h-72 overflow-auto">
            <table className="data tabular">
              <thead><tr><th>Rank</th><th>Parameters</th><th>CV MSE</th><th>± std</th><th>CV MAE</th><th>CV R²</th></tr></thead>
              <tbody>{ex.cv_results.map((r: any, i: number) => (
                <tr key={i} className={r.rank === 1 ? "font-semibold" : ""}>
                  <td>{r.rank}</td><td className="text-xs">{Object.entries(r.params).map(([k, v]) => `${k}=${v}`).join(", ")}</td>
                  <td>{num(r.mse)}</td><td>{num(r.mse_std, 2)}</td><td>{num(r.mae)}</td><td>{num(r.r2)}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </Card>
        {m.algorithm === "lstm" && ex.lstm?.history ? (
          <Card title="Deep-learning callbacks: EarlyStopping + ModelCheckpoint"
            subtitle={`${ex.lstm.epochs_run} of max ${ex.lstm.max_epochs} epochs run (patience ${ex.lstm.patience}); best weights restored and checkpointed at epoch ${ex.lstm.best_epoch}`}>
            <LossCurve loss={ex.lstm.history.loss} valLoss={ex.lstm.history.val_loss} bestEpoch={ex.lstm.best_epoch} />
          </Card>
        ) : ex.insight?.length ? (
          <Card title={ex.insight[0].kind === "importance" ? "Feature importance (impurity)" : "Standardized coefficients"} subtitle="Top features of the fitted model">
            <HBars items={ex.insight.slice(0, 12).map((f: any) => ({ label: f.feature.slice(0, 28), value: f.value }))}
              domain={ex.insight[0].kind === "importance" ? [0, "auto"] : ["auto", "auto"]} />
          </Card>
        ) : null}
      </div>
      {m.algorithm === "random_forest" && <EnsembleView modelId={m.id} />}
    </div>
  );
}

function PlainSummary({ result }: { result: any }) {
  const lb: any[] = result.leaderboard ?? [];
  const win = lb.find((r) => r.selected);
  if (!win) return null;
  const r2 = win.test.r2;
  const b = result.baseline;
  return (
    <Card title={<span className="flex items-center gap-2"><Crown size={16} className="text-[#b7791f]" /> Result in plain words</span>}>
      <div className="grid gap-5 md:grid-cols-[3fr_2fr]">
        <div className="space-y-2 text-[15px] leading-relaxed">
          <p><b>{lb.length} models</b> were trained on {result.n_train.toLocaleString()} older records and tested on the {result.n_test.toLocaleString()} most recent ones they never saw.</p>
          <p>The winner is <b>{ALGO_LABEL[win.algorithm]}</b>: <span className="text-[var(--text-secondary)]">{ALGO_PLAIN[win.algorithm]}</span></p>
          <p>It explains <b>{explained(r2)}</b> of the <Term k="r2">ups and downs</Term> in data it never saw.</p>
          <p><GradeBadge grade={gradeOf(r2)} /> <span className="text-sm text-[var(--text-secondary)]">· {GRADE_INFO[gradeOf(r2)]?.text}</span></p>
          {b && <p className="text-sm">Its average error is <b>{Math.abs(Math.round(b.mae_improvement * 100))}% {b.mae_improvement >= 0 ? "smaller" : "larger"}</b> than the <Term k="naive">simple guess</Term>.</p>}
          <p className="text-sm text-[var(--text-secondary)]">{/promoted/i.test(result.champion_decision ?? "")
            ? "It is now the model used for predictions. The previous version is kept and can be restored."
            : /kept/i.test(result.champion_decision ?? "") ? "The model already in use scored better, so it stays in charge." : ""}</p>
          <Link to={`/datasets/${result.dataset_id}`} className="btn btn-primary mt-1 inline-flex">See the forecast →</Link>
        </div>
        <div>
          <HBars domain={[0, 100]} format={(v) => `${v.toFixed(0)}%`}
            items={lb.map((r) => ({ label: r.label + (r.selected ? " ★" : ""), value: Math.max(0, r.test.r2 * 100), color: ALGO_COLOR[r.algorithm] }))} />
          <p className="text-center text-xs text-[var(--text-secondary)]">Ups &amp; downs explained on unseen data · ★ = winner</p>
        </div>
      </div>
    </Card>
  );
}

export default function RunDetail() {
  const { technical } = useMode();
  const { id = "" } = useParams();
  const q = useQuery({
    queryKey: ["run", id], queryFn: () => api<Run>(`/runs/${id}`),
    refetchInterval: (s) => (s.state.data?.status === "running" || s.state.data?.status === "queued" ? 1500 : false),
  });
  const [sel, setSel] = useState<string | null>(null);
  const result = q.data?.result;
  const live = useQuery({ queryKey: ["forecast", q.data?.dataset_id], enabled: !!result?.latest_forecast && !!q.data?.dataset_id,
    queryFn: () => api<any>(`/forecast/${q.data!.dataset_id}`) });
  useEffect(() => { if (result && !sel) setSel(result.best_model_id); }, [result?.best_model_id]);
  if (q.isLoading) return <Spinner />;
  if (q.error) return <ErrorBox error={q.error} />;
  const run = q.data!;
  if (run.kind !== "pipeline") {
    return (
      <Card title={`Job ${run.id}`} actions={<StatusBadge status={run.status} />}>
        <ProgressBar value={run.progress} />
        <p className="mt-2 text-sm">{run.stage} — {run.message}</p>
        {run.error && <ErrorBox error={run.error} />}
        {run.result?.log && <pre className="mt-3 max-h-96 overflow-auto rounded bg-gray-50 p-2 text-xs">{run.result.log.join("\n")}</pre>}
      </Card>
    );
  }
  const lb: any[] = result?.leaderboard ?? [];
  return (
    <div className="space-y-4">
      <header className="flex items-start justify-between">
        <div>
          <div className="text-xs text-[var(--text-secondary)]"><Link to="/runs" className="hover:underline">Runs</Link> / {run.id}</div>
          <h1 className="text-xl font-semibold">{technical ? "Pipeline run — " : "Training result: "}<Link to={`/datasets/${run.dataset_id}`} className="hover:text-[#1b64be]">{result?.dataset_name ?? run.dataset_id}</Link></h1>
          <p className="text-sm text-[var(--text-secondary)]">Started {when(run.started_at ?? run.created_at)} · took {duration(run.started_at, run.finished_at ?? undefined)}{technical && ` · grid “${run.config?.grid}”`}</p>
        </div>
        <StatusBadge status={run.status} />
      </header>
      {run.status !== "completed" && (
        <Card><ProgressBar value={run.progress ?? 0} /><p className="mt-2 text-sm">{run.message}</p>{run.error && <div className="mt-2"><ErrorBox error={run.error.split("\n")[0]} /></div>}</Card>
      )}
      {result && <PlainSummary result={result} />}
      {(technical || run.status !== "completed") && <div className="grid gap-4 xl:grid-cols-[3fr_2fr]">
        <Card title="Architecture (Fig. 2) — stage status for this run">
          <Architecture stages={run.stages} trained={result?.algorithms ?? run.config?.algorithms ?? []} selected={result?.best_algorithm} recommended={result?.recommendation?.recommended} />
        </Card>
        <Card title="Stage log">
          <ol className="space-y-2 text-sm">
            {Object.entries(run.stages ?? {}).map(([k, s]) => (
              <li key={k} className="flex items-start gap-2"><span className="w-[88px] shrink-0"><StatusBadge status={s.status === "pending" ? "pending" : s.status} /></span>
                <div className="min-w-0"><div className="font-medium">{s.label}</div>{s.detail && <div className="text-xs text-[var(--text-secondary)]">{s.detail}</div>}</div></li>
            ))}
          </ol>
        </Card>
      </div>}
      {result && technical && (
        <>
          <div className="grid gap-4 xl:grid-cols-[3fr_2fr]">
            <Card title="Leaderboard — hold-out test set" subtitle="★ = selected by lowest cross-validated MSE (test metrics are reported, never used for selection)">
              <table className="data tabular">
                <thead><tr><th>Model</th><th>Test R²</th><th>MSE</th><th>RMSE</th><th>MAE</th><th>CV R²</th><th>Tuning time</th></tr></thead>
                <tbody>{lb.map((r) => (
                  <tr key={r.algorithm} onClick={() => setSel(r.model_id)} className={`cursor-pointer ${sel === r.model_id ? "bg-blue-50/60" : ""}`}>
                    <td><span className="flex items-center gap-1.5"><AlgoSwatch color={ALGO_COLOR[r.algorithm]} />{r.label}{r.selected && " ★"}
                      {r.algorithm === result.recommendation.recommended && <Badge tone="blue"><Sparkles size={10} /> recommended</Badge>}</span></td>
                    <td>{num(r.test.r2)}</td><td>{num(r.test.mse)}</td><td>{num(r.test.rmse)}</td><td>{num(r.test.mae)}</td><td>{num(r.cv.r2)}</td><td>{Math.round(r.fit_seconds)}s</td>
                  </tr>
                ))}</tbody>
              </table>
              <div className="mt-3">
                <HBars items={lb.map((r) => ({ label: r.label, value: r.test.r2, color: ALGO_COLOR[r.algorithm] }))}
                  domain={[Math.min(0, ...lb.map((r) => r.test.r2)), 1]} />
                <p className="text-center text-xs text-[var(--text-secondary)]">Hold-out R² by model</p>
              </div>
            </Card>
            <div className="space-y-4">
              <Card title="Outcome">
                <KV items={[
                  ["Recommended", ALGO_LABEL[result.recommendation.recommended] + ` (${result.recommendation.mode})`],
                  ["Recommended model's test rank", `${result.recommended_rank_in_leaderboard} of ${lb.length}`],
                  ["Selected (CV)", ALGO_LABEL[result.best_algorithm]],
                  ...(result.baseline ? [["vs naive forecast", `${result.baseline.mae_improvement >= 0 ? "" : "⚠ "}MAE ${num(result.baseline.model.mae, 3)} vs ${num(result.baseline.naive.mae, 3)} for "same as ${result.baseline.horizon} step(s) earlier" (${(result.baseline.mae_improvement * 100).toFixed(1)}% ${result.baseline.mae_improvement >= 0 ? "better" : "worse"}); naive R² ${num(result.baseline.naive.r2, 3)}`] as [string, string]] : []),
                  ["Model management", result.champion_decision],
                  ["History", `${result.drift.status} — ${result.drift.message}`],
                  ["Samples", `${result.n_train.toLocaleString()} train / ${result.n_test.toLocaleString()} test`],
                ]} />
              </Card>
              {result.latest_forecast && (live.data ?? result.latest_forecast) && (() => {
                const f = live.data ?? result.latest_forecast;
                return (
                  <Card title={`Next forecast — ${result.target} for ${String(f.target_time).slice(0, 10)}`}
                    subtitle={live.data ? "Live, from the current champion · risk by percentile of historical values" : "Snapshot taken when this run finished"}>
                    <RiskGauge risk={f} />
                  </Card>
                );
              })()}
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            {lb.map((r) => (
              <button key={r.model_id} onClick={() => setSel(r.model_id)} className={`btn ${sel === r.model_id ? "!border-gray-800 font-semibold" : ""}`}>
                <AlgoSwatch color={ALGO_COLOR[r.algorithm]} /> {r.label}
              </button>
            ))}
          </div>
          {sel && <ModelPanel key={sel} modelId={sel} temporal={result.task_type === "timeseries"} />}
        </>
      )}
    </div>
  );
}
