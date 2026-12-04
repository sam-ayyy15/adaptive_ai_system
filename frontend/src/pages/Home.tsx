import { useQuery } from "@tanstack/react-query";
import { AlertOctagon, AlertTriangle, ArrowRight, CheckCircle2, Database, Info, ShieldCheck, Sparkles, Trophy } from "lucide-react";
import type { ReactElement } from "react";
import { Link } from "react-router-dom";
import { Card, ErrorBox, GradeBadge, Spinner, Term } from "../components/ui";
import { api } from "../lib/api";
import { RISK_COLOR } from "../lib/format";
import { explained, GRADE_INFO, plainFor } from "../lib/plain";

const BAND_ICON: Record<string, ReactElement> = {
  Low: <CheckCircle2 size={20} />, Moderate: <Info size={20} />, High: <AlertTriangle size={20} />, Critical: <AlertOctagon size={20} />,
};

/** Home: passes the "5-second test" (what is this, what is the answer, can I trust it). */
export default function Home() {
  const sum = useQuery({ queryKey: ["summary"], queryFn: () => api<any[]>("/summary") });
  const flu = useQuery({ queryKey: ["forecast", "ilinet_nat"], queryFn: () => api<any>("/forecast/ilinet_nat") });
  const meta = useQuery({ queryKey: ["meta-model"], queryFn: () => api<any>("/meta/model") });
  const ev = meta.data?.latest?.evaluation?.strategies;

  return (
    <div className="mx-auto max-w-[1100px] space-y-6">
      <header>
        <h1 className="text-[26px] font-bold leading-tight">Prediction models that pick themselves, and say how far to trust them</h1>
        <p className="mt-2 max-w-3xl text-[15px] leading-relaxed text-[var(--text-secondary)]">
          Give the system real data. It builds five different kinds of prediction model, tests them fairly on data they have
          never seen, keeps the most reliable one, and turns its prediction into a clear risk level with a likely range.
        </p>
      </header>

      {/* ------------------------------------------------ live answer */}
      {flu.data && (
        <section className="card grid gap-4 p-5 md:grid-cols-[1fr_auto]" style={{ borderLeft: `6px solid ${RISK_COLOR[flu.data.risk_band]}` }}>
          <div>
            <div className="text-xs font-semibold uppercase tracking-wide text-[var(--text-secondary)]">Live example · US flu activity (CDC data)</div>
            <div className="mt-2 flex flex-wrap items-baseline gap-x-3 gap-y-1">
              <span className="text-4xl font-bold">{flu.data.prediction.toFixed(1)}%</span>
              <span className="text-[15px] text-[var(--text-secondary)]">of doctor visits forecast to be flu-like illness, week of {new Date(flu.data.target_time).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}</span>
            </div>
            <div className="mt-2 flex items-center gap-2 text-[15px] font-semibold">
              <span style={{ color: RISK_COLOR[flu.data.risk_band] }} className="inline-flex">{BAND_ICON[flu.data.risk_band]}</span>
              {flu.data.risk_band} risk: higher than {Math.round(flu.data.percentile)}% of past weeks
            </div>
            <p className="mt-1 text-sm text-[var(--text-secondary)]">
              Likely between {flu.data.interval.low.toFixed(1)}% and {flu.data.interval.high.toFixed(1)}%. A hospital would activate its winter surge plan now.
            </p>
          </div>
          <Link to="/flu" className="btn btn-primary self-center !px-5 !py-3 !text-[15px]">Open the flu warning <ArrowRight size={16} /></Link>
        </section>
      )}

      {/* ------------------------------------------------ 3 steps */}
      <section className="grid gap-3 md:grid-cols-3">
        {[
          [<Database size={18} key="i" />, "1. Real data in", "Flu reports, stock prices, electricity demand, house sales, pulled from public sources."],
          [<Trophy size={18} key="i" />, "2. Five models compete", "Each is tuned and tested on data it has never seen. The most reliable one wins and is saved."],
          [<ShieldCheck size={18} key="i" />, "3. An answer you can act on", "A forecast, how unusual it is (Low → Critical) and a likely range that was checked against past errors."],
        ].map(([icon, h, d]) => (
          <div key={String(h)} className="card p-4">
            <div className="flex items-center gap-2 font-semibold"><span className="text-[#1b64be]">{icon}</span>{h}</div>
            <p className="mt-1 text-sm leading-relaxed text-[var(--text-secondary)]">{d}</p>
          </div>
        ))}
      </section>

      {/* ------------------------------------------------ results */}
      <Card title="Results on 8 real-world questions"
        subtitle="Every score is measured on recent data the models never saw during training">
        {sum.isLoading && <Spinner />}
        {sum.error && <ErrorBox error={sum.error} />}
        {sum.data && (
          <table className="data">
            <thead><tr>
              <th>Question</th><th>How good?</th>
              <th><Term k="r2">Ups &amp; downs explained</Term></th>
              <th><Term k="naive">vs simple guess</Term></th><th />
            </tr></thead>
            <tbody>
              {sum.data.map((d) => {
                const p = plainFor(d.id, d.name, d.target);
                const c = d.champion;
                return (
                  <tr key={d.id}>
                    <td className="py-2.5"><div className="font-medium">{p.question}</div><div className="text-xs text-[var(--text-secondary)]">{d.source}</div></td>
                    <td>{c ? <div><GradeBadge grade={c.grade} /><div className="text-xs text-[var(--text-secondary)]">{GRADE_INFO[c.grade]?.text}</div></div> : "—"}</td>
                    <td className="tabular text-[15px] font-semibold">{explained(c?.r2)}</td>
                    <td className="tabular text-sm">{d.vs_naive == null ? <span className="text-[var(--text-secondary)]" title="Not a time series: there is no 'last value' to repeat">—</span>
                      : Math.abs(d.vs_naive) < 0.02 ? "about the same"
                      : `${Math.abs(Math.round(d.vs_naive * 100))}% ${d.vs_naive > 0 ? "better" : "worse"}`}</td>
                    <td><Link to={`/datasets/${d.id}`} className="inline-flex items-center gap-1 whitespace-nowrap text-sm font-medium text-[#1757ac] hover:underline">Open <ArrowRight size={14} /></Link></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
        <p className="mt-3 text-xs text-[var(--text-secondary)]">
          Some questions are genuinely hard (stock-market turbulence, a single household's next hour). The system reports that honestly instead of hiding it.
        </p>
      </Card>

      {/* ------------------------------------------------ honest finding */}
      {ev && (
        <section className="card flex gap-3 p-4">
          <Sparkles size={20} className="mt-0.5 shrink-0 text-[#1b64be]" />
          <div className="text-sm leading-relaxed">
            <div className="font-semibold">What we learned about choosing models</div>
            The original paper picks a model with fixed rules (for example "time series → neural network"). Tested on {meta.data.latest.n_instances} real
            datasets, those rules chose the best model only {Math.round(ev.rules_only.top1_accuracy * 100)}% of the time. A model that learns from past
            experiments did as well as the best fixed choice ({Math.round(ev.hybrid.top1_accuracy * 100)}% vs {Math.round(ev.always_gradient_boosting.top1_accuracy * 100)}%).
            So the system always trains and fairly tests every model instead of trusting a rule.{" "}
            <Link to="/how" className="font-medium text-[#1757ac] hover:underline">How it works →</Link>
          </div>
        </section>
      )}
    </div>
  );
}

