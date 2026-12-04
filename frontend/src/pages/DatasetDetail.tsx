import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Crown, ExternalLink, Play, RefreshCw, Sparkles, TrendingDown, TrendingUp } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { ForecastChart, HBars, Histogram, SeriesChart } from "../components/charts";
import RiskGauge from "../components/RiskGauge";
import { AlgoSwatch, Badge, Card, ErrorBox, GradeBadge, KV, Spinner, Tabs, Term } from "../components/ui";
import { Technical, useMode } from "../lib/mode";
import { ALGO_PLAIN, explained, FIELD_LABELS, fmtValue, gradeOf, GRADE_INFO, plainFor, type PlainDataset } from "../lib/plain";
import { api, post, type DatasetSpec, type ModelRec } from "../lib/api";
import { ALGO_COLOR, ALGO_FAMILY, ALGO_LABEL, ALGO_ORDER, num, pct, when } from "../lib/format";

type Tab = "predict" | "results" | "data" | "profile" | "train" | "models";

const MF_GROUPS: [string, string[]][] = [
  ["Size & shape", ["log_n_rows", "n_raw_features", "log_n_design_features", "dim_ratio"]],
  ["Feature types", ["cat_ratio", "num_ratio"]],
  ["Missing data", ["missing_cell_ratio", "missing_row_ratio"]],
  ["Correlation & collinearity", ["mean_abs_feat_corr", "max_abs_feat_corr", "high_corr_pair_ratio", "mean_abs_target_corr", "max_abs_target_corr"]],
  ["Target distribution", ["target_skew", "target_kurtosis", "target_cv", "mean_abs_feature_skew"]],
  ["Landmarkers (quick CV R²)", ["landmark_linear_r2", "landmark_tree_r2", "linear_minus_tree"]],
  ["Temporal dependency", ["is_temporal", "target_acf1", "target_acf_max", "ljungbox_p"]],
];

function DataTab({ id, plain }: { id: string; plain: PlainDataset }) {
  const { technical } = useMode();
  const q = useQuery({ queryKey: ["preview", id], queryFn: () => api(`/datasets/${id}/preview`) });
  if (q.isLoading) return <Spinner label="Loading real data…" />;
  if (q.error) return <ErrorBox error={q.error} />;
  const p = q.data;
  const cols = Object.keys(p.head[0] ?? {}).slice(0, 12);
  return (
    <div className="space-y-4">
      <Card title={technical ? `Target: ${p.spec.target}` : (p.target_series.histogram ? "How the real values are spread" : "The real data over time") + (plain.unit ? ` · ${plain.unit}` : "")}
        subtitle={technical ? `${p.shape[0].toLocaleString()} rows × ${p.shape[1]} columns` : `${p.shape[0].toLocaleString()} real records from ${p.spec.source}`}>
        {p.target_series.histogram
          ? <Histogram counts={p.target_series.histogram.counts} edges={p.target_series.histogram.edges} />
          : <SeriesChart x={p.target_series.x} y={p.target_series.y} name={p.spec.target} />}
      </Card>
      {technical && <><Card title="Columns">
        <div className="max-h-80 overflow-auto">
          <table className="data tabular">
            <thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th><th>Mean</th><th>Min</th><th>Max</th></tr></thead>
            <tbody>{p.columns.map((c: any) => (
              <tr key={c.name}><td className="font-medium">{c.name}{c.name === p.spec.target && <Badge tone="blue">target</Badge>}</td>
                <td>{c.dtype}</td><td>{c.missing}</td><td>{c.unique}</td><td>{num(c.mean)}</td><td>{num(c.min)}</td><td>{num(c.max)}</td></tr>
            ))}</tbody>
          </table>
        </div>
      </Card>
      <Card title={p.spec.time_col ? "Most recent rows" : "Sample rows"}>
        <div className="overflow-auto">
          <table className="data tabular">
            <thead><tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{p.head.slice(0, 12).map((r: any, i: number) => (
              <tr key={i}>{cols.map((c) => <td key={c}>{typeof r[c] === "number" ? num(r[c], 5) : String(r[c] ?? "—").slice(0, 19)}</td>)}</tr>
            ))}</tbody>
          </table>
        </div>
      </Card></>}
    </div>
  );
}

function ProfileTab({ id }: { id: string }) {
  const q = useQuery({ queryKey: ["profile", id], queryFn: () => api(`/datasets/${id}/profile`) });
  if (q.isLoading) return <Spinner label="Computing meta-features (profiling, correlations, landmarkers, autocorrelation)…" />;
  if (q.error) return <ErrorBox error={q.error} />;
  const p = q.data, rec = p.recommendation;
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <Card title="Smart Adaptive Module — recommendation"
        subtitle={rec.mode === "hybrid" ? `Ranked by the meta-model (learned from ${rec.meta_model?.n_instances ?? "real"} datasets); paper rules explain the profile and break ties` : "Rule layer only (no meta-model trained yet)"}>
        <div className="mb-3 flex items-center gap-2 rounded-lg bg-blue-50 p-3 text-sm">
          <Sparkles size={16} className="text-[#1b64be]" />
          <span>Recommended: <b>{ALGO_LABEL[rec.recommended]}</b> ({ALGO_FAMILY[rec.recommended]})</span>
        </div>
        <HBars domain={[0, 1]} format={(v) => v.toFixed(2)}
          items={rec.ranking.filter((r: any) => r.eligible).map((r: any) => ({ label: ALGO_LABEL[r.algorithm], value: r.score, color: ALGO_COLOR[r.algorithm] }))} />
        <table className="data tabular mt-2">
          <thead><tr><th>Algorithm</th><th>Score</th><th>Rule score</th><th>Meta-model P(best)</th></tr></thead>
          <tbody>{rec.ranking.map((r: any) => (
            <tr key={r.algorithm} className={r.eligible ? "" : "opacity-50"}>
              <td><span className="flex items-center gap-1.5"><AlgoSwatch color={ALGO_COLOR[r.algorithm]} />{ALGO_LABEL[r.algorithm]}{!r.eligible && " (n/a — needs time series)"}</span></td>
              <td>{num(r.score, 3)}</td><td>{num(r.rule_score, 3)}</td><td>{r.meta_probability === null ? "—" : pct(r.meta_probability, 0)}</td>
            </tr>
          ))}</tbody>
        </table>
        <p className="mt-3 text-xs text-[var(--text-secondary)]">{rec.explanation}</p>
      </Card>
      <div className="space-y-4">
        <Card title="Rules fired (paper Sec. V-C)">
          <ul className="space-y-2 text-sm">
            {p.rules.map((r: any) => (
              <li key={r.rule} className="flex gap-2"><CheckCircle2 size={16} className="mt-0.5 shrink-0 text-[var(--good)]" />
                <div><div className="font-medium">{r.rule.replaceAll("_", " ")}</div>
                  <div className="text-xs text-[var(--text-secondary)]">{r.condition} → {Object.keys(r.recommends).map((a) => ALGO_LABEL[a]).join(", ")}</div></div>
              </li>
            ))}
          </ul>
        </Card>
        {rec.similar_datasets?.length > 0 && (
          <Card title="Most similar datasets in the meta-knowledge base" subtitle="Nearest neighbours in standardized meta-feature space">
            <table className="data"><thead><tr><th>Dataset</th><th>Best algorithm there</th><th>Distance</th></tr></thead>
              <tbody>{rec.similar_datasets.map((s: any) => (
                <tr key={s.dataset_id}><td>{s.name}</td><td><span className="flex items-center gap-1.5"><AlgoSwatch color={ALGO_COLOR[s.best_algorithm]} />{ALGO_LABEL[s.best_algorithm]}</span></td><td className="tabular">{num(s.distance, 3)}</td></tr>
              ))}</tbody></table>
          </Card>
        )}
      </div>
      <Card title="Meta-features" subtitle={`${p.n_samples.toLocaleString()} samples · ${p.n_design_features} model features · ${p.task_type}`} className="xl:col-span-2">
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {MF_GROUPS.map(([g, keys]) => (
            <div key={g}><div className="mb-1 text-xs font-semibold text-[var(--text-secondary)]">{g}</div>
              <KV items={keys.map((k) => [k, num(p.meta_features[k], 3)])} /></div>
          ))}
        </div>
        {Object.keys(p.columns.dropped ?? {}).length > 0 && (
          <p className="mt-3 text-xs text-[var(--text-secondary)]">Dropped by preprocessing: {Object.entries(p.columns.dropped).map(([c, why]) => `${c} (${why})`).join(", ")}</p>
        )}
      </Card>
    </div>
  );
}

function TrainTab({ id }: { id: string }) {
  const nav = useNavigate();
  const prof = useQuery({ queryKey: ["profile", id], queryFn: () => api(`/datasets/${id}/profile`) });
  const sys = useQuery({ queryKey: ["system"], queryFn: () => api("/system") });
  const eligible: string[] = prof.data?.recommendation.ranking.filter((r: any) => r.eligible).map((r: any) => r.algorithm) ?? [];
  const [algos, setAlgos] = useState<string[]>([]);
  const [grid, setGrid] = useState("full");
  const [refresh, setRefresh] = useState(false);
  useEffect(() => { if (eligible.length && !algos.length) setAlgos(eligible); }, [eligible.join()]);
  const start = useMutation({
    mutationFn: () => post("/runs", { dataset_id: id, algorithms: algos, grid, refresh }),
    onSuccess: (run) => nav(`/runs/${run.id}`),
  });
  if (prof.isLoading) return <Spinner label="Profiling dataset…" />;
  const top2 = prof.data?.recommendation.ranking.filter((r: any) => r.eligible).slice(0, 2).map((r: any) => r.algorithm) ?? [];
  const g = sys.data?.grids?.[grid] ?? {};
  return (
    <Card title="Launch a pipeline run" subtitle="Each selected model is tuned with GridSearchCV on the training split; the hold-out split is used only for reporting.">
      <div className="grid gap-5 md:grid-cols-2">
        <div>
          <div className="mb-2 flex items-center gap-2 text-sm font-medium">Models
            <button className="btn !px-2 !py-0.5 text-xs" onClick={() => setAlgos(eligible)}>All applicable</button>
            <button className="btn !px-2 !py-0.5 text-xs" onClick={() => setAlgos(top2)}>Recommended top-2</button>
          </div>
          {ALGO_ORDER.map((a) => {
            const ok = eligible.includes(a);
            return (
              <label key={a} className={`flex items-center gap-2 py-1 text-sm ${ok ? "" : "opacity-40"}`}>
                <input type="checkbox" disabled={!ok} checked={algos.includes(a)}
                  onChange={(e) => setAlgos(e.target.checked ? [...algos, a] : algos.filter((x) => x !== a))} />
                <AlgoSwatch color={ALGO_COLOR[a]} /> {ALGO_LABEL[a]} <span className="text-xs text-[var(--text-secondary)]">{ALGO_FAMILY[a]}</span>
                {a === prof.data?.recommendation.recommended && <Badge tone="blue"><Sparkles size={10} /> recommended</Badge>}
                {!ok && <span className="text-xs">requires time-series data</span>}
              </label>
            );
          })}
        </div>
        <div className="space-y-3">
          <label className="block text-sm font-medium">Hyperparameter grid
            <select className="mt-1 block w-full rounded-md border px-2 py-1.5 text-sm" value={grid} onChange={(e) => setGrid(e.target.value)}>
              <option value="full">Full grid (thorough)</option><option value="kb">Reduced grid (fast)</option>
            </select>
          </label>
          <div className="rounded-lg bg-gray-50 p-2 text-xs">
            {algos.map((a) => <div key={a}><b>{ALGO_LABEL[a]}</b>: {Object.entries(g[a] ?? {}).map(([k, v]) => `${k} ∈ {${(v as any[]).join(", ")}}`).join(" · ")}</div>)}
          </div>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={refresh} onChange={(e) => setRefresh(e.target.checked)} /> Fetch the latest data from the source first</label>
          <button className="btn btn-primary" disabled={!algos.length || start.isPending} onClick={() => start.mutate()}>
            <Play size={14} /> {start.isPending ? "Submitting…" : `Run pipeline (${algos.length} model${algos.length === 1 ? "" : "s"})`}
          </button>
          {algos.includes("lstm") && <p className="text-xs text-[var(--text-secondary)]">The LSTM trains on CPU with early stopping; expect a few minutes.</p>}
          {start.error && <ErrorBox error={start.error} />}
        </div>
      </div>
    </Card>
  );
}

function ModelsTab({ id }: { id: string }) {
  const qc = useQueryClient();
  const h = useQuery({ queryKey: ["history", id], queryFn: () => api(`/history/${id}`) });
  const promote = useMutation({ mutationFn: (mid: string) => post(`/models/${mid}/promote`), onSuccess: () => qc.invalidateQueries({ queryKey: ["history", id] }) });
  if (h.isLoading) return <Spinner />;
  if (h.error) return <ErrorBox error={h.error} />;
  const { runs, drift, models } = h.data;
  if (!models.length) return <p className="text-sm text-[var(--text-secondary)]">No models yet — launch a run from the Train tab.</p>;
  return (
    <div className="space-y-4">
      {drift && (
        <Card title="Historical analysis" subtitle={`${runs.length} evaluated run(s)`}>
          <div className="flex items-start gap-2 text-sm">
            {drift.status === "degraded" ? <TrendingDown size={16} className="text-[var(--critical)]" /> : <TrendingUp size={16} className="text-[var(--good)]" />}
            <span><b className="capitalize">{drift.status}</b> — {drift.message}</span>
          </div>
          {runs.length > 1 && <div className="mt-3"><SeriesChart x={runs.map((r: any) => r.created_at)} y={runs.map((r: any) => r.r2)} name="best test R²" height={200} /></div>}
        </Card>
      )}
      <Card title="Model registry" subtitle="Every trained model is versioned and persisted; the champion serves predictions.">
        <div className="overflow-auto">
          <table className="data tabular">
            <thead><tr><th>Model</th><th>Ver.</th><th>CV R²</th><th>Test R²</th><th>RMSE</th><th>MAE</th><th>Params</th><th>Created</th><th>Run</th><th /></tr></thead>
            <tbody>{models.map((m: ModelRec) => (
              <tr key={m.id}>
                <td><span className="flex items-center gap-1.5"><AlgoSwatch color={ALGO_COLOR[m.algorithm]} />{ALGO_LABEL[m.algorithm]}</span></td>
                <td>v{m.version}</td><td>{num(m.cv.r2)}</td><td>{num(m.test.r2)}</td><td>{num(m.test.rmse)}</td><td>{num(m.test.mae)}</td>
                <td className="max-w-56 truncate text-xs" title={JSON.stringify(m.params)}>{Object.entries(m.params).map(([k, v]) => `${k}=${v}`).join(", ")}</td>
                <td className="text-xs text-[var(--text-secondary)]">{when(m.created_at)}</td>
                <td><Link className="text-xs text-[#1b64be] hover:underline" to={`/runs/${m.run_id}`}>{m.run_id.slice(0, 6)}</Link></td>
                <td>{m.is_champion ? <Badge tone="good"><Crown size={11} /> champion</Badge> :
                  <button className="btn !px-2 !py-0.5 text-xs" onClick={() => promote.mutate(m.id)}>Promote</button>}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

const RISK_WORDS: Record<string, string> = {
  Low: "a normal level", Moderate: "above the usual level", High: "well above normal", Critical: "among the highest levels on record",
};

function ForecastSentence({ f, plain }: { f: any; plain: PlainDataset }) {
  const time = f.target_time ? String(f.target_time).slice(11, 16) : "";
  const when_ = f.target_time ? new Date(String(f.target_time).slice(0, 10)).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })
    + (time && time !== "00:00" ? ` ${time}` : "") : "";
  return (
    <div className="space-y-1.5 text-[15px] leading-relaxed">
      <p>{when_ ? <>Expected for <b>{when_}</b>: </> : "Prediction: "}<b className="text-xl">{fmtValue(f.prediction, plain)}</b>{plain.unit === "US$" ? "" : (plain.unit.startsWith("%") ? "" : " ") + plain.unit}</p>
      {f.interval && <p className="text-sm text-[var(--text-secondary)]"><Term k="range">Likely range</Term>: {fmtValue(f.interval.low, plain)} to {fmtValue(f.interval.high, plain)}
        {f.interval.validated_coverage != null && <> (right {Math.round(f.interval.validated_coverage)}% of the time in past checks{f.interval.validated_coverage < 80 && <b className="text-[var(--text-primary)]">, so treat it as optimistic</b>})</>}</p>}
      <p className="text-sm">That is higher than <Term k="percentile">{Math.round(f.percentile)}% of past values</Term>: {RISK_WORDS[f.risk_band] ?? ""}.</p>
    </div>
  );
}

function PredictTab({ spec, plain }: { spec: DatasetSpec; plain: PlainDataset }) {
  const { technical } = useMode();
  const qc = useQueryClient();
  const fc = useQuery({ queryKey: ["forecast", spec.id], enabled: spec.task_type === "timeseries" && !!spec.champion,
    queryFn: () => api(`/forecast/${spec.id}`) });
  const latest = useMutation({ mutationFn: () => api(`/forecast/${spec.id}?refresh=true`),
    onSuccess: (d) => { qc.setQueryData(["forecast", spec.id], d); qc.invalidateQueries({ queryKey: ["datasets"] }); } });
  const champ = useQuery({ queryKey: ["champion-model", spec.champion?.id], enabled: !!spec.champion, queryFn: () => api<ModelRec>(`/models/${spec.champion!.id}`) });
  const [inputs, setInputs] = useState<Record<string, any>>({});
  const [showAll, setShowAll] = useState(false);
  const pr = useMutation({ mutationFn: () => post(`/predict/${spec.id}`, { inputs }) });
  const schema: any[] = champ.data?.extra?.schema ?? [];
  useEffect(() => { if (schema.length) setInputs(Object.fromEntries(schema.map((s) => [s.name, s.default]))); }, [champ.data?.id]);
  // show an answer straight away for a typical case, so the tab is never empty
  useEffect(() => { if (spec.task_type !== "timeseries" && Object.keys(inputs).length && !pr.data && !pr.isPending) pr.mutate(); }, [inputs]);
  if (!spec.champion) return <p className="text-sm text-[var(--text-secondary)]">No model trained yet. Open "Which model won" and press Train.</p>;
  const champLabel = `${ALGO_LABEL[spec.champion.algorithm]} v${spec.champion.version}`;

  if (spec.task_type === "timeseries") {
    const f: any = fc.data;
    return (
      <Card title={plain.question} subtitle={technical ? `${champLabel} · horizon ${spec.horizon} step(s) ahead · risk scored by percentile` : `Answered by the best model (${ALGO_LABEL[spec.champion.algorithm]}) using the latest real data`}
        actions={spec.live ? <button className="btn" disabled={latest.isPending} onClick={() => latest.mutate()}>
          <RefreshCw size={14} className={latest.isPending ? "animate-spin" : ""} /> {latest.isPending ? "Getting latest data…" : "Get latest data"}</button> : undefined}>
        {(fc.isLoading) && <Spinner label="Forecasting…" />}
        {(fc.error || latest.error) && <ErrorBox error={fc.error || latest.error} />}
        {f && (
          <div className="grid gap-6 lg:grid-cols-[2fr_3fr]">
            <div className="space-y-4">
              <ForecastSentence f={f} plain={plain} />
              <RiskGauge risk={f} />
              <Technical><div className="text-xs text-[var(--text-secondary)]">{spec.target} for {f.target_time.slice(0, 16)} · last observation {f.origin_time.slice(0, 10)} = {num(f.last_observed)}</div></Technical>
            </div>
            <ForecastChart x={f.history.x} y={f.history.y} forecast={{ t: f.target_time, value: f.prediction, low: f.interval?.low, high: f.interval?.high }} />
          </div>
        )}
      </Card>
    );
  }

  // tabular: ask only for the inputs that matter most (from the model's own feature importances)
  const insight: any[] = champ.data?.extra?.insight ?? [];
  const ranked: string[] = [];
  for (const it of insight) {
    const name = schema.find((sc) => it.feature === sc.name || String(it.feature).startsWith(sc.name + "_"))?.name;
    if (name && !ranked.includes(name)) ranked.push(name);
  }
  const keyInputs = (ranked.length ? ranked : schema.map((sc) => sc.name)).slice(0, 8);
  const shown = showAll || technical ? schema : schema.filter((sc) => keyInputs.includes(sc.name)).sort((a, b) => keyInputs.indexOf(a.name) - keyInputs.indexOf(b.name));
  return (
    <Card title={plain.question} subtitle={schema.length > shown.length
      ? `Fill in the ${shown.length} inputs that matter most to the model; the other ${schema.length - shown.length} use typical values.`
      : "Change any input; defaults are typical values from the data."}>
      <div className="grid max-h-[420px] gap-2 overflow-auto md:grid-cols-3 xl:grid-cols-4">
        {shown.map((s) => (
          <label key={s.name} className="text-xs" title={s.name}>{technical ? s.name : FIELD_LABELS[s.name] ?? s.name}
            {s.type === "categorical" ? (
              <select className="mt-0.5 block w-full rounded-md border px-2 py-1 text-sm" value={inputs[s.name] ?? ""} onChange={(e) => setInputs({ ...inputs, [s.name]: e.target.value })}>
                {s.options.map((o: string) => <option key={o}>{o}</option>)}
              </select>
            ) : (
              <input type="number" step="any" className="mt-0.5 block w-full rounded-md border px-2 py-1 text-sm" value={inputs[s.name] ?? ""}
                title={`range in data: ${num(s.min)} – ${num(s.max)}`} onChange={(e) => setInputs({ ...inputs, [s.name]: e.target.value })} />
            )}
          </label>
        ))}
      </div>
      <div className="mt-3 flex items-center gap-3">
        <button className="btn btn-primary" disabled={pr.isPending} onClick={() => pr.mutate()}><Play size={14} /> Predict</button>
        {!technical && schema.length > keyInputs.length && <button className="text-sm text-[#1757ac] hover:underline" onClick={() => setShowAll(!showAll)}>{showAll ? "Show key inputs only" : `Show all ${schema.length} inputs`}</button>}
      </div>
      {pr.error && <div className="mt-3"><ErrorBox error={pr.error} /></div>}
      {pr.data && <div className="mt-4 grid max-w-3xl gap-4 md:grid-cols-2"><ForecastSentence f={pr.data} plain={plain} /><RiskGauge risk={pr.data} /></div>}
      <Technical><p className="mt-2 text-xs text-[var(--text-secondary)]">{champLabel}</p></Technical>
    </Card>
  );
}

function ResultsTab({ spec, plain }: { spec: DatasetSpec; plain: PlainDataset }) {
  const nav = useNavigate();
  const run = useQuery({ queryKey: ["run-of-champion", spec.champion?.id], enabled: !!spec.champion,
    queryFn: async () => { const m = await api<ModelRec>(`/models/${spec.champion!.id}`); return api(`/runs/${m.run_id}`); } });
  const train = useMutation({ mutationFn: () => post("/runs", { dataset_id: spec.id, algorithms: "all", grid: "full" }), onSuccess: (r: any) => nav(`/runs/${r.id}`) });
  const trainBtn = (
    <button className="btn btn-primary" disabled={train.isPending} onClick={() => train.mutate()}>
      <Play size={14} /> {train.isPending ? "Starting…" : spec.champion ? "Retrain with latest data" : "Train models"}</button>
  );
  if (!spec.champion) return <Card title="No models yet" actions={trainBtn}><p className="text-sm">Train all five models on this data; it takes a few minutes.</p></Card>;
  if (run.isLoading) return <Spinner />;
  if (run.error) return <ErrorBox error={run.error} />;
  const res = (run.data as any)?.result;
  const lb: any[] = res?.leaderboard ?? [];
  const win = lb.find((r) => r.selected) ?? lb[0];
  const r2 = spec.champion.test.r2;
  const b = res?.baseline;
  return (
    <div className="grid gap-4 xl:grid-cols-[3fr_2fr]">
      <Card title="Which model won?" subtitle={`All ${lb.length} models were trained on older data and tested on the most recent ${res?.n_test?.toLocaleString() ?? ""} records they never saw`} actions={trainBtn}>
        <HBars domain={[0, 100]} format={(v) => `${v.toFixed(0)}%`}
          items={lb.map((r) => ({ label: r.label + (r.selected ? " ★" : ""), value: Math.max(0, r.test.r2 * 100), color: ALGO_COLOR[r.algorithm] }))} />
        <p className="text-center text-xs text-[var(--text-secondary)]"><Term k="r2">Share of the ups and downs explained</Term>, on unseen data (higher is better) · ★ = model in charge</p>
        {train.error && <div className="mt-2"><ErrorBox error={train.error} /></div>}
      </Card>
      <Card title={<span className="flex items-center gap-2"><Crown size={16} className="text-[#b7791f]" /> {win ? ALGO_LABEL[win.algorithm] : ""} is in charge</span>}>
        <div className="space-y-3 text-sm leading-relaxed">
          <p className="text-[var(--text-secondary)]">{win ? ALGO_PLAIN[win.algorithm] : ""}</p>
          <div><GradeBadge grade={gradeOf(r2)} /> <span className="text-[var(--text-secondary)]">· {GRADE_INFO[gradeOf(r2)]?.text}</span></div>
          <p>It explains <b>{explained(r2)}</b> of the ups and downs in data it never saw.</p>
          {b && <p>Compared with the <Term k="naive">simple guess</Term> "{spec.horizon > 1 ? `same as ${spec.horizon} steps earlier` : "same as last time"}", its average error is <b>{Math.abs(Math.round(b.mae_improvement * 100))}% {b.mae_improvement >= 0 ? "smaller" : "larger"}</b>{b.mae_improvement < 0.05 && b.mae_improvement >= 0 ? " (only a small gain: this is hard to predict)" : ""}.</p>}
          <p className="text-xs text-[var(--text-secondary)]">Chosen because it scored best when tested on held-back slices of the past (<Term k="cv">cross-validation</Term>), not because of the final test, so the final score is a fair estimate.
            {win && lb[0] && lb.slice().sort((a, c) => c.test.r2 - a.test.r2)[0].algorithm !== win.algorithm && " That is why it is not always the tallest bar."}</p>
        </div>
      </Card>
    </div>
  );
}

export default function DatasetDetail() {
  const { technical } = useMode();
  const { id = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const tab = (params.get("tab") as Tab) || "predict";
  const setTab = (t: Tab) => setParams({ tab: t }, { replace: true });
  const ds = useQuery({ queryKey: ["datasets", "all"], queryFn: () => api<DatasetSpec[]>("/datasets?all=true") });
  const spec = ds.data?.find((d) => d.id === id);
  if (ds.isLoading) return <Spinner />;
  if (!spec) return <ErrorBox error={`Unknown dataset ${id}`} />;
  const plain = plainFor(spec.id, spec.name, spec.target);
  const simpleTabs: { key: Tab; label: string }[] = [
    { key: "predict", label: spec.task_type === "timeseries" ? "Forecast" : "Make a prediction" },
    { key: "results", label: "Which model won" }, { key: "data", label: "The data" },
  ];
  const techTabs: { key: Tab; label: string }[] = [
    { key: "profile", label: "Profile & recommendation" }, { key: "train", label: "Train (advanced)" }, { key: "models", label: "Models & history" },
  ];
  const visible = technical ? [...simpleTabs, ...techTabs] : simpleTabs;
  const active = visible.some((t) => t.key === tab) ? tab : "predict";
  return (
    <div className="space-y-4">
      <header>
        <div className="text-xs text-[var(--text-secondary)]"><Link to="/datasets" className="hover:underline">Datasets</Link> / {spec.domain}</div>
        <h1 className="text-xl font-semibold">{technical ? spec.name : plain.question}</h1>
        <p className="mt-1 max-w-4xl text-sm text-[var(--text-secondary)]">{technical ? spec.description : <>{plain.why} Data: {spec.name}.</>}</p>
        <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-[var(--text-secondary)]">
          <a href={spec.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 hover:underline">{spec.source} <ExternalLink size={11} /></a>
          <span>·</span><span>updated {when(spec.fetched_at)}</span>
          {technical && <><span>·</span><span>{spec.citation}</span></>}
          {technical && spec.task_type === "timeseries" && <><span>·</span><span>freq {spec.freq}, horizon {spec.horizon}, window {spec.window}</span></>}
        </div>
      </header>
      <Tabs<Tab> value={active} onChange={setTab} tabs={visible} />
      {active === "predict" && <PredictTab spec={spec} plain={plain} />}
      {active === "results" && <ResultsTab spec={spec} plain={plain} />}
      {active === "data" && <DataTab id={id} plain={plain} />}
      {active === "profile" && <ProfileTab id={id} />}
      {active === "train" && <TrainTab id={id} />}
      {active === "models" && <ModelsTab id={id} />}
    </div>
  );
}
