import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ExternalLink, RefreshCw, Upload } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlgoSwatch, Badge, Card, ErrorBox, GradeBadge, Spinner } from "../components/ui";
import { useMode } from "../lib/mode";
import { explained, gradeOf, plainFor } from "../lib/plain";
import { api, post, type DatasetSpec } from "../lib/api";
import { ALGO_COLOR, ALGO_LABEL, num, when } from "../lib/format";

function SimpleCard({ d }: { d: DatasetSpec }) {
  const p = plainFor(d.id, d.name, d.target);
  const r2 = d.champion?.test.r2;
  return (
    <Link to={`/datasets/${d.id}`} className="card group flex flex-col p-4 transition hover:border-[#1b64be]">
      <div className="text-[15px] font-semibold leading-snug group-hover:text-[#1b64be]">{p.question}</div>
      <div className="mt-1 text-xs text-[var(--text-secondary)]">{d.source}{d.live ? " · updated live" : ""}</div>
      {p.why && <p className="mt-2 text-sm leading-relaxed text-[var(--text-secondary)]">{p.why}</p>}
      <div className="mt-auto flex items-end justify-between pt-3">
        {d.champion ? (
          <div><GradeBadge grade={gradeOf(r2)} /><div className="text-xs text-[var(--text-secondary)]">explains {explained(r2)} of the ups and downs</div></div>
        ) : <span className="text-sm text-[var(--text-secondary)]">not trained yet</span>}
        <span className="text-sm font-medium text-[#1757ac]">Open →</span>
      </div>
    </Link>
  );
}

function DatasetCard({ d }: { d: DatasetSpec }) {
  const qc = useQueryClient();
  const refresh = useMutation({
    mutationFn: () => post(`/datasets/${d.id}/refresh`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["datasets"] }),
  });
  return (
    <div className="card flex flex-col p-4">
      <div className="flex items-start justify-between gap-2">
        <Link to={`/datasets/${d.id}`} className="text-[14px] font-semibold leading-snug hover:text-[#1b64be]">{d.name}</Link>
        <div className="flex shrink-0 gap-1">
          <Badge tone={d.task_type === "timeseries" ? "blue" : "neutral"}>{d.task_type === "timeseries" ? "time series" : "tabular"}</Badge>
          {d.live && <Badge tone="good">live API</Badge>}
        </div>
      </div>
      <p className="mt-1 line-clamp-3 text-xs text-[var(--text-secondary)]">{d.description}</p>
      <div className="mt-2 text-xs text-[var(--text-secondary)]">
        <a href={d.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 hover:underline">{d.source} <ExternalLink size={11} /></a>
        {" · "}target <code className="text-[var(--text-primary)]">{d.target}</code>
        {d.n_rows ? <> · {d.n_rows.toLocaleString()} rows</> : null}
      </div>
      <div className="mt-auto flex items-center justify-between pt-3">
        <div className="text-xs">
          {d.champion ? (
            <span className="flex items-center gap-1.5"><AlgoSwatch color={ALGO_COLOR[d.champion.algorithm]} />
              {ALGO_LABEL[d.champion.algorithm]} · R² {num(d.champion.test.r2, 3)}</span>
          ) : <span className="text-[var(--text-secondary)]">not trained yet</span>}
        </div>
        <div className="flex gap-1.5">
          {d.group !== "upload" && (
            <button className="btn !px-2 !py-1 text-xs" disabled={refresh.isPending} onClick={() => refresh.mutate()}
              title={`Fetch the latest data from ${d.source}. Last fetched ${when(d.fetched_at)}`}>
              <RefreshCw size={12} className={refresh.isPending ? "animate-spin" : ""} /> {refresh.isPending ? "Fetching" : "Refresh"}
            </button>
          )}
          <Link to={`/datasets/${d.id}`} className="btn btn-primary !px-2.5 !py-1 text-xs">Open</Link>
        </div>
      </div>
      {refresh.error && <div className="mt-2"><ErrorBox error={refresh.error} /></div>}
      <div className="mt-1 text-[10.5px] text-[var(--text-secondary)]">Last fetched: {when(d.fetched_at)}</div>
    </div>
  );
}

function UploadForm() {
  const nav = useNavigate();
  const qc = useQueryClient();
  const [form, setForm] = useState({ name: "", target: "", time_col: "", freq: "D", horizon: "1", window: "24", description: "" });
  const [file, setFile] = useState<File | null>(null);
  const [columns, setColumns] = useState<string[]>([]);
  const up = useMutation({
    mutationFn: () => {
      const fd = new FormData();
      fd.append("file", file!);
      Object.entries(form).forEach(([k, v]) => fd.append(k, k === "freq" && !form.time_col ? "" : v));
      return post<DatasetSpec>("/datasets/upload", fd);
    },
    onSuccess: (d) => { qc.invalidateQueries({ queryKey: ["datasets"] }); nav(`/datasets/${d.id}`); },
  });
  const set = (k: string) => (e: any) => setForm({ ...form, [k]: e.target.value });
  const onFile = async (f: File | null) => {
    setFile(f);
    if (f) {
      const head = (await f.slice(0, 4096).text()).split(/\r?\n/)[0];
      setColumns(head.split(",").map((c) => c.trim().replace(/^"|"$/g, "")));
    }
  };
  return (
    <Card title="Upload your own CSV" subtitle="Real data only — the pipeline profiles it, recommends a model and tunes it like the built-in datasets.">
      <div className="grid gap-3 md:grid-cols-4">
        <label className="text-xs">CSV file<input type="file" accept=".csv" className="mt-1 block w-full text-xs" onChange={(e) => onFile(e.target.files?.[0] ?? null)} /></label>
        <label className="text-xs">Name<input className="mt-1 w-full rounded-md border px-2 py-1.5 text-sm" value={form.name} onChange={set("name")} /></label>
        <label className="text-xs">Target column
          <select className="mt-1 w-full rounded-md border px-2 py-1.5 text-sm" value={form.target} onChange={set("target")}>
            <option value="">—</option>{columns.map((c) => <option key={c}>{c}</option>)}
          </select>
        </label>
        <label className="text-xs">Time column (optional → time series)
          <select className="mt-1 w-full rounded-md border px-2 py-1.5 text-sm" value={form.time_col} onChange={set("time_col")}>
            <option value="">none (tabular)</option>{columns.map((c) => <option key={c}>{c}</option>)}
          </select>
        </label>
        {form.time_col && <>
          <label className="text-xs">Frequency
            <select className="mt-1 w-full rounded-md border px-2 py-1.5 text-sm" value={form.freq} onChange={set("freq")}>
              <option value="h">hourly</option><option value="D">daily</option><option value="W">weekly</option>
            </select>
          </label>
          <label className="text-xs">Forecast horizon (steps)<input type="number" min={1} className="mt-1 w-full rounded-md border px-2 py-1.5 text-sm" value={form.horizon} onChange={set("horizon")} /></label>
          <label className="text-xs">Look-back window (steps)<input type="number" min={4} className="mt-1 w-full rounded-md border px-2 py-1.5 text-sm" value={form.window} onChange={set("window")} /></label>
        </>}
      </div>
      <div className="mt-3 flex items-center gap-3">
        <button className="btn btn-primary" disabled={!file || !form.name || !form.target || up.isPending} onClick={() => up.mutate()}>
          <Upload size={14} /> {up.isPending ? "Uploading…" : "Upload & register"}
        </button>
        {up.error && <ErrorBox error={up.error} />}
      </div>
    </Card>
  );
}

export default function Datasets() {
  const { technical } = useMode();
  const [showAll, setShowAll] = useState(false);
  const [upload, setUpload] = useState(false);
  const q = useQuery({ queryKey: ["datasets", showAll], queryFn: () => api<DatasetSpec[]>(`/datasets?all=${showAll}`) });
  if (q.isLoading) return <Spinner />;
  if (q.error) return <ErrorBox error={q.error} />;
  const groups = new Map<string, DatasetSpec[]>();
  q.data!.forEach((d) => groups.set(d.domain, [...(groups.get(d.domain) ?? []), d]));
  return (
    <div className="space-y-5">
      <header className="flex items-end justify-between">
        <div>
          <h1 className="text-xl font-semibold">Datasets</h1>
          <p className="text-sm text-[var(--text-secondary)]">{technical
            ? "Real-world regression problems from the paper’s application domains, fetched from public APIs and repositories."
            : "Eight real-world questions the system answers. Open one to see its forecast and which model won."}</p>
        </div>
        <div className="flex gap-2">
          {technical && <label className="flex items-center gap-1.5 text-sm"><input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} /> include meta-knowledge-base datasets</label>}
          <button className="btn" onClick={() => setUpload(!upload)}><Upload size={14} /> Upload CSV</button>
        </div>
      </header>
      {upload && <UploadForm />}
      {[...groups.entries()].map(([domain, ds]) => (
        <section key={domain}>
          <h2 className="mb-2 text-sm font-semibold text-[var(--text-secondary)]">{domain} <span className="font-normal">({ds.length})</span></h2>
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">{ds.map((d) => technical ? <DatasetCard key={d.id} d={d} /> : <SimpleCard key={d.id} d={d} />)}</div>
        </section>
      ))}
    </div>
  );
}
