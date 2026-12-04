import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertOctagon, AlertTriangle, CheckCircle2, ClipboardCheck, Database, Info, Printer, RefreshCw, ShieldCheck,
} from "lucide-react";
import { useState, type ReactElement } from "react";
import { useMode } from "../lib/mode";
import { Link } from "react-router-dom";
import {
  CartesianGrid, ComposedChart, ErrorBar, Legend, Line, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis,
} from "recharts";
import { PredVsActual } from "../components/charts";
import { Card, ErrorBox, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { RISK_COLOR, shortDate } from "../lib/format";

type Band = "Low" | "Moderate" | "High" | "Critical";

interface Bulletin {
  title: string;
  generated_at: string;
  forecast: { week_start: string; week_end: string; value: number; low: number; high: number; percentile: number; band: Band };
  current: { week_start: string; value: number; previous: number; change: number; rising_weeks: number };
  season: {
    label: string; week_of_season: number; typical_now: number; ratio_to_typical: number | null; typical_peak: number;
    typical_peak_month: string; last_season_peak: number; last_season_peak_week: string; seasons_compared: string[];
    excluded: string[]; seasons_this_high_now: number;
  };
  thresholds: { moderate: number; high: number; critical: number };
  reference_period: { from: string; to: string };
  playbook: Record<Band, { summary: string; actions: string[] }>;
  action_level: Band;
  backtest: {
    period: { from: string; to: string; weeks: number; seasons: string[] };
    mae: number; rmse: number; r2: number; naive_mae: number; naive_rmse: number; naive_r2: number;
    improvement_mae: number; improvement_rmse: number; within_half_point: number; band_accuracy: number;
    surge_weeks: number; surge_caught: number; critical_weeks: number; critical_caught: number;
    false_alarms: number; calm_weeks: number;
    series: { x: string[]; actual: number[]; forecast: number[]; naive: number[] };
  };
  chart: { week: number; label: string; this_season: number | null; last_season: number | null; typical: number | null;
    forecast: number | null; low: number | null; high: number | null }[];
  narrative: Record<"headline" | "timing" | "risk" | "trend" | "season" | "range" | "trust", string>;
  model: { id: string; algorithm: string; version: number; trained_at: string; run_id: string; params: Record<string, unknown> };
  data: { source: string; url: string; latest_week_in_data: string; source_last_updated: string | null; refreshed_now: boolean };
  glossary: { term: string; meaning: string }[];
  disclaimer: string;
}

const BANDS: Band[] = ["Low", "Moderate", "High", "Critical"];
const ICON: Record<Band, (s: number) => ReactElement> = {
  Low: (s) => <CheckCircle2 size={s} />,
  Moderate: (s) => <Info size={s} />,
  High: (s) => <AlertTriangle size={s} />,
  Critical: (s) => <AlertOctagon size={s} />,
};
const p2 = (v: number) => `${v.toFixed(2)}%`;
const fmtDate = (s: string, opts: Intl.DateTimeFormatOptions = { day: "numeric", month: "short", year: "numeric" }) =>
  new Date(s + (s.length === 10 ? "T00:00:00" : "")).toLocaleDateString("en-GB", opts);

function BandIcon({ band, size = 16 }: { band: Band; size?: number }) {
  return <span style={{ color: RISK_COLOR[band] }} className="inline-flex shrink-0">{ICON[band](size)}</span>;
}

/** Use case: Flu-Surge Early Warning, the weekly bulletin a hospital capacity planner reads. */
export default function FluSurge() {
  const { technical } = useMode();
  const qc = useQueryClient();
  const [refreshing, setRefreshing] = useState(false);
  const q = useQuery({ queryKey: ["flu-surge"], queryFn: () => api<Bulletin>("/usecases/flu-surge") });

  const refresh = async () => {
    setRefreshing(true);
    try {
      qc.setQueryData(["flu-surge"], await api<Bulletin>("/usecases/flu-surge?refresh=true"));
    } finally {
      setRefreshing(false);
    }
  };

  if (q.isLoading) return <Spinner label="Preparing this week's bulletin…" />;
  if (q.error) return <ErrorBox error={q.error} />;
  const b = q.data!;
  const f = b.forecast;
  const t = b.thresholds;
  const bt = b.backtest;
  const ranges: Record<Band, string> = {
    Low: `below ${p2(t.moderate)}`,
    Moderate: `${p2(t.moderate)} – ${p2(t.high)}`,
    High: `${p2(t.high)} – ${p2(t.critical)}`,
    Critical: `${p2(t.critical)} or more`,
  };
  const pctRange: Record<Band, string> = { Low: "below the 50th", Moderate: "50th–75th", High: "75th–90th", Critical: "90th and above" };

  return (
    <div className="mx-auto max-w-[1180px] space-y-5">
      {/* ------------------------------------------------ header */}
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="text-xs font-medium uppercase tracking-wide text-[var(--text-secondary)]">
            Use case · Healthcare demand forecasting (paper Sec. III-A)
          </div>
          <h1 className="mt-1 text-2xl font-bold">Flu Surge Early Warning</h1>
          <p className="mt-1 text-sm text-[var(--text-secondary)]">
            Weekly bulletin for hospital capacity planning, United States (national). Issued {fmtDate(b.generated_at.slice(0, 10))} ·
            {" "}CDC data through the week of {fmtDate(b.data.latest_week_in_data)}
            {b.data.source_last_updated && <> · CDC last updated {fmtDate(b.data.source_last_updated)}</>}
          </p>
        </div>
        <div className="flex gap-2 print:hidden">
          <button className="btn" onClick={refresh} disabled={refreshing}>
            <RefreshCw size={15} className={refreshing ? "animate-spin" : ""} /> {refreshing ? "Pulling latest CDC data…" : "Refresh from CDC"}
          </button>
          <button className="btn btn-primary" onClick={() => window.print()}><Printer size={15} /> Print bulletin</button>
        </div>
      </header>

      {/* ------------------------------------------------ hero */}
      <section className="card overflow-hidden" style={{ borderLeft: `6px solid ${RISK_COLOR[f.band]}` }}>
        <div className="grid gap-6 p-5 md:grid-cols-[1.5fr_1fr]">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold">
              <BandIcon band={f.band} size={20} />
              <span className="uppercase tracking-wide">{f.band} risk · next reported week</span>
            </div>
            <div className="mt-0.5 text-sm text-[var(--text-secondary)]">Action level: {b.playbook[f.band].summary}</div>
            <p className="mt-3 text-[19px] font-semibold leading-snug">{b.narrative.headline}</p>
            <p className="mt-2 text-[15px] leading-relaxed">{b.narrative.risk}</p>
            <p className="mt-2 text-sm leading-relaxed text-[var(--text-secondary)]">{b.narrative.trend}</p>
            <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">{b.narrative.timing}</p>
          </div>
          <div className="grid grid-cols-2 gap-3 self-start">
            <Mini label={`Forecast, week of ${fmtDate(f.week_start, { day: "numeric", month: "short" })}`}
              value={p2(f.value)} hint={`likely ${f.low.toFixed(1)}–${f.high.toFixed(1)}%`} />
            <Mini label="Rank in reference history" value={`${f.percentile.toFixed(0)}th`} hint="percentile" />
            <Mini label="Last observed week" value={p2(b.current.value)}
              hint={`${b.current.change >= 0 ? "▲" : "▼"} ${Math.abs(b.current.change).toFixed(2)} pts vs week before`} />
            <Mini label="vs a typical season now" value={b.season.ratio_to_typical ? `${b.season.ratio_to_typical.toFixed(1)}×` : "—"}
              hint={`typical ≈ ${b.season.typical_now.toFixed(1)}%`} />
          </div>
        </div>
      </section>

      {/* ------------------------------------------------ season chart */}
      <Card title={`Where we are in the ${b.season.label} flu season`}
        subtitle="% of all outpatient doctor visits that are for influenza-like illness, by week of the CDC flu season (starts in early October)">
        <SeasonChart b={b} />
        <p className="mt-3 text-sm leading-relaxed">{b.narrative.season}</p>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">
          “Typical season” = median of {b.season.seasons_compared.length} recent seasons ({b.season.seasons_compared[0]} to{" "}
          {b.season.seasons_compared.at(-1)}); {b.season.excluded.join(", ")} excluded because COVID-19 measures suppressed flu that winter.
          Dashed horizontal lines are the risk thresholds.
        </p>
      </Card>

      {/* ------------------------------------------------ meaning + actions */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="What the risk levels mean" subtitle="Thresholds in real units, set by where a week ranks in the reference history">
          <table className="data">
            <thead><tr><th>Level</th><th>Weekly ILI %</th><th>Meaning</th></tr></thead>
            <tbody>
              {BANDS.map((band) => (
                <tr key={band} style={band === f.band ? { background: "#f6f7f9", fontWeight: 600 } : undefined}>
                  <td><span className="flex items-center gap-1.5 whitespace-nowrap"><BandIcon band={band} />{band}{band === f.band && <span className="ml-1 text-[11px] font-normal text-[var(--text-secondary)]">(forecast)</span>}</span></td>
                  <td className="tabular whitespace-nowrap">{ranges[band]}
                    <div className="text-[11px] font-normal text-[var(--text-secondary)]">{pctRange[band]} percentile</div></td>
                  <td className="text-[var(--text-secondary)]" style={{ fontWeight: 400 }}>{b.playbook[band].summary}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs leading-relaxed text-[var(--text-secondary)]">
            Reference history: {fmtDate(b.reference_period.from, { month: "short", year: "numeric" })} – {fmtDate(b.reference_period.to, { month: "short", year: "numeric" })},
            the weeks the model was trained on. Example: next week's {p2(f.value)} is above the Critical threshold of {p2(t.critical)},
            meaning fewer than 1 week in 10 in that history was this high.
          </p>
        </Card>

        <Card title={<span className="flex items-center gap-2"><ClipboardCheck size={17} /> What to do this week</span>}
          subtitle={`Example hospital checklist for the ${f.band} level`}>
          <div className="mb-3 flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-semibold"
            style={{ background: "#f6f7f9", borderLeft: `4px solid ${RISK_COLOR[f.band]}` }}>
            <BandIcon band={f.band} /> {b.playbook[f.band].summary}
          </div>
          <ol className="space-y-2">
            {b.playbook[f.band].actions.map((a, i) => (
              <li key={a} className="flex gap-3 text-sm leading-snug">
                <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-[var(--axis)] text-[11px] font-semibold">{i + 1}</span>
                {a}
              </li>
            ))}
          </ol>
          <details className="mt-4 text-sm print:hidden">
            <summary className="cursor-pointer text-[var(--text-secondary)]">Checklists for the other levels</summary>
            <div className="mt-2 space-y-3">
              {BANDS.filter((x) => x !== f.band).map((band) => (
                <div key={band}>
                  <div className="flex items-center gap-1.5 font-semibold"><BandIcon band={band} /> {band}: {b.playbook[band].summary}</div>
                  <ul className="ml-6 mt-1 list-disc text-[var(--text-secondary)]">{b.playbook[band].actions.map((a) => <li key={a}>{a}</li>)}</ul>
                </div>
              ))}
            </div>
          </details>
        </Card>
      </div>

      {/* ------------------------------------------------ trust */}
      <Card title={<span className="flex items-center gap-2"><ShieldCheck size={17} /> Can you trust this forecast?</span>}
        subtitle={`Backtest: the model forecast each of the ${bt.period.weeks} weeks from ${fmtDate(bt.period.from, { month: "short", year: "numeric" })} to ${fmtDate(bt.period.to, { month: "short", year: "numeric" })} one week ahead, without having seen them in training`}>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Mini label="Average error" value={`±${bt.mae.toFixed(2)} pts`} hint={`${(bt.within_half_point * 100).toFixed(0)}% of weeks within ±0.5 pts`} />
          <Mini label="vs “next week = this week”" value={`${(bt.improvement_mae * 100).toFixed(0)}% better`}
            hint={`naive guess error ±${bt.naive_mae.toFixed(2)} pts`} />
          <Mini label="Surge weeks caught" value={`${bt.surge_caught} / ${bt.surge_weeks}`}
            hint={`real High/Critical weeks forecast as High or Critical (${((bt.surge_caught / bt.surge_weeks) * 100).toFixed(0)}%); of the ${bt.critical_weeks} Critical weeks, ${bt.critical_caught} were flagged`} />
          <Mini label="False alarms" value={`${bt.false_alarms} / ${bt.calm_weeks}`}
            hint="calm weeks wrongly flagged as High or Critical" />
        </div>
        <div className="mt-4">
          <PredVsActual x={bt.series.x} actual={bt.series.actual} predicted={bt.series.forecast} color="var(--series-1)" temporal height={260} />
        </div>
        <p className="mt-2 text-sm leading-relaxed">{b.narrative.trust}</p>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">{b.narrative.range}</p>
      </Card>

      {/* ------------------------------------------------ how it works */}
      <Card title="How this bulletin is produced" subtitle="The paper's pipeline (Fig. 2), applied to one real problem">
        <ol className="grid gap-3 md:grid-cols-5">
          {[
            ["Collect", "Weekly CDC ILINet surveillance data, 2002 to last week, pulled live from the Delphi Epidata API."],
            ["Profile", "The system notices the data is weekly and seasonal, and suggests which models usually suit that kind of data."],
            ["Compete", "5 models (Random Forest, Gradient Boosting, Linear Regression, ElasticNet, LSTM neural network) each try many settings, scored only on past weeks they did not learn from."],
            ["Select", `The most reliable one is put in charge: ${b.model.algorithm} (version ${b.model.version}).`],
            ["Score risk", "Next week's forecast is ranked against history and turned into Low / Moderate / High / Critical."],
          ].map(([h, d], i) => (
            <li key={h} className="rounded-lg border border-[var(--border)] p-3">
              <div className="text-xs font-semibold text-[var(--text-secondary)]">Step {i + 1}</div>
              <div className="font-semibold">{h}</div>
              <div className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">{d}</div>
            </li>
          ))}
        </ol>
        {technical && <p className="mt-3 text-xs text-[var(--text-secondary)] print:hidden">
          Full details: <Link className="text-[#1757ac] underline" to={`/runs/${b.model.run_id}`}>training run & leaderboard</Link> ·{" "}
          <Link className="text-[#1757ac] underline" to="/datasets/ilinet_nat?tab=profile">data profile & recommendation</Link> ·{" "}
          <Link className="text-[#1757ac] underline" to="/datasets/ilinet_nat?tab=models">model versions & history</Link>
        </p>}
      </Card>

      {/* ------------------------------------------------ glossary + source */}
      <div className="grid gap-5 lg:grid-cols-[1.4fr_1fr]">
        <Card title="Glossary">
          <dl className="space-y-2 text-sm">
            {b.glossary.map((g) => (
              <div key={g.term}><dt className="font-semibold">{g.term}</dt><dd className="text-[var(--text-secondary)]">{g.meaning}</dd></div>
            ))}
          </dl>
        </Card>
        <Card title={<span className="flex items-center gap-2"><Database size={16} /> Data & model</span>}>
          <dl className="space-y-2 text-sm">
            <div><dt className="font-semibold">Source</dt><dd className="text-[var(--text-secondary)]">{b.data.source}. <a className="text-[#1757ac] underline" href={b.data.url} target="_blank" rel="noreferrer">API docs</a></dd></div>
            <div><dt className="font-semibold">Latest week in data</dt><dd className="text-[var(--text-secondary)]">{fmtDate(b.data.latest_week_in_data)}</dd></div>
            <div><dt className="font-semibold">Model</dt><dd className="text-[var(--text-secondary)]">{b.model.algorithm} v{b.model.version}, trained {shortDate(b.model.trained_at)}</dd></div>
            {technical && <div><dt className="font-semibold">Backtest fit</dt><dd className="text-[var(--text-secondary)]">R² {bt.r2.toFixed(3)} (naive {bt.naive_r2.toFixed(3)}), RMSE {bt.rmse.toFixed(3)} pts</dd></div>}
          </dl>
          <p className="mt-3 rounded-lg bg-[#f6f7f9] p-2.5 text-xs leading-relaxed text-[var(--text-secondary)]">{b.disclaimer}</p>
        </Card>
      </div>
    </div>
  );
}

function Mini({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg border border-[var(--border)] px-3 py-2.5">
      <div className="text-[11px] font-medium text-[var(--text-secondary)]">{label}</div>
      <div className="tabular mt-0.5 text-xl font-semibold">{value}</div>
      {hint && <div className="text-[11px] text-[var(--text-secondary)]">{hint}</div>}
    </div>
  );
}

const AXIS = { stroke: "var(--axis)", tick: { fill: "var(--text-secondary)", fontSize: 11 }, tickLine: false } as const;

function SeasonChart({ b }: { b: Bulletin }) {
  const data = b.chart.map((d) => ({
    ...d,
    err: d.low != null && d.high != null && d.forecast != null ? [d.forecast - d.low, d.high - d.forecast] : undefined,
    point: d.low != null ? d.forecast : null,
  }));
  const ymax = Math.ceil(Math.max(...data.flatMap((d) => [d.this_season ?? 0, d.last_season ?? 0, d.typical ?? 0, d.high ?? 0])) + 0.5);
  const thr: [Band, number][] = [["Moderate", b.thresholds.moderate], ["High", b.thresholds.high], ["Critical", b.thresholds.critical]];
  return (
    <ResponsiveContainer width="100%" height={340}>
      <ComposedChart data={data} margin={{ top: 10, right: 118, left: 0, bottom: 0 }}>
        <CartesianGrid stroke="var(--grid)" vertical={false} />
        <XAxis dataKey="label" {...AXIS} interval={3} />
        <YAxis {...AXIS} width={44} domain={[0, ymax]} tickFormatter={(v) => `${v}%`} />
        {thr.map(([band, y]) => (
          <ReferenceLine key={band} y={y} stroke={RISK_COLOR[band]} strokeDasharray="4 4" strokeWidth={1.5}
            label={{ value: `${band} ≥ ${y.toFixed(2)}%`, position: "right", fill: "var(--text-secondary)", fontSize: 11 }} />
        ))}
        <Tooltip
          contentStyle={{ borderRadius: 8, border: "1px solid var(--border)", fontSize: 12 }}
          formatter={(v: unknown, name: unknown) => (typeof v === "number" ? [`${v.toFixed(2)}%`, String(name)] : [String(v), String(name)])}
          labelFormatter={(l: unknown) => `Week of ${String(l)}`} />
        <Legend iconType="plainline" wrapperStyle={{ fontSize: 12 }}
          formatter={(v: unknown) => <span style={{ color: "var(--text-secondary)" }}>{String(v)}</span>} />
        <Line dataKey="typical" name="Typical season (median)" stroke="#9a9a9a" strokeWidth={2} strokeDasharray="2 3" dot={false} isAnimationActive={false} connectNulls />
        <Line dataKey="last_season" name="Last season" stroke="var(--series-3)" strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
        <Line dataKey="this_season" name={`This season (${b.season.label})`} stroke="var(--series-1)" strokeWidth={2.5} dot={false} isAnimationActive={false} />
        <Line dataKey="forecast" name="Next-week forecast" stroke="var(--series-2)" strokeWidth={2.5} strokeDasharray="5 4" dot={false} isAnimationActive={false} connectNulls />
        <Scatter dataKey="point" name="Forecast with likely range" fill="var(--series-2)" stroke="#fff" strokeWidth={2} legendType="none" isAnimationActive={false}>
          <ErrorBar dataKey="err" width={8} stroke="var(--series-2)" strokeWidth={2} direction="y" />
        </Scatter>
      </ComposedChart>
    </ResponsiveContainer>
  );
}
