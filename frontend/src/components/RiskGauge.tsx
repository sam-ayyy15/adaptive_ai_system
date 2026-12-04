import { AlertOctagon, AlertTriangle, CheckCircle2, Info } from "lucide-react";
import type { ReactElement } from "react";
import { num, RISK_COLOR } from "../lib/format";
import { useMode } from "../lib/mode";

const ICON: Record<string, ReactElement> = {
  Low: <CheckCircle2 size={16} />,
  Moderate: <Info size={16} />,
  High: <AlertTriangle size={16} />,
  Critical: <AlertOctagon size={16} />,
};

export interface RiskResult {
  prediction: number;
  percentile: number;
  risk_band: string;
  bands: { from: number; to: number; label: string }[];
  interval?: { low: number; high: number; coverage: number; group?: string; validated_coverage?: number | null };
}

/** Percentile risk scoring (Fig. 2): band segments use the reserved status palette, always with icon + label. */
export default function RiskGauge({ risk, unit }: { risk: RiskResult; unit?: string }) {
  const p = Math.min(100, Math.max(0, risk.percentile));
  const { technical } = useMode();
  const scale = (
    <>
      <div className="relative mt-4 h-4">
        <div className="flex h-3 gap-[2px] overflow-hidden rounded">
          {risk.bands.map((b) => (
            <div key={b.label} style={{ width: `${b.to - b.from}%`, background: RISK_COLOR[b.label], opacity: 0.85 }} />
          ))}
        </div>
        <div className="absolute -top-1 h-5 w-[3px] rounded bg-[var(--text-primary)] ring-2 ring-white" style={{ left: `calc(${p}% - 1.5px)` }} />
      </div>
      <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-[var(--text-secondary)]">
        {risk.bands.map((b) => (
          <span key={b.label} className="flex items-center gap-1">
            <span style={{ color: RISK_COLOR[b.label] }}>{ICON[b.label]}</span>
            {b.label}{technical && ` ${b.from}–${Math.round(b.to)}`}
          </span>
        ))}
      </div>
    </>
  );
  if (!technical) {
    // simple view: the band and where the forecast sits on the Low → Critical scale; numbers are in the sentence above
    return (
      <div className="rounded-lg bg-[#f6f7f9] p-3">
        <div className="flex items-center gap-1.5 text-[15px] font-semibold">
          <span style={{ color: RISK_COLOR[risk.risk_band] }} className="inline-flex">{ICON[risk.risk_band]}</span>{risk.risk_band} risk
        </div>
        {scale}
      </div>
    );
  }
  return (
    <div>
      <div className="flex items-baseline gap-3">
        <div className="text-3xl font-semibold">{num(risk.prediction)}{unit && <span className="ml-1 text-base font-normal text-[var(--text-secondary)]">{unit}</span>}</div>
        <div className="flex items-center gap-1 text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
          <span style={{ color: RISK_COLOR[risk.risk_band] }}>{ICON[risk.risk_band]}</span>
          {risk.risk_band} risk · {p.toFixed(0)}th percentile
        </div>
      </div>
      {risk.interval && (
        <div className="mt-1 text-xs text-[var(--text-secondary)]">
          {risk.interval.coverage}% interval: {num(risk.interval.low)} – {num(risk.interval.high)}
          {risk.interval.validated_coverage != null
            ? ` · validated coverage ${risk.interval.validated_coverage.toFixed(0)}% on unseen ${risk.interval.group === "elevated" ? "high-level" : "normal-level"} cases`
            : " · coverage not validated"}
          {risk.interval.validated_coverage != null && risk.interval.validated_coverage < 80 && (
            <span className="ml-1 font-semibold text-[var(--text-primary)]">(⚠ under-covers: treat the range as optimistic)</span>)}
        </div>
      )}
      {scale}
      <p className="mt-1 text-xs text-[var(--text-secondary)]">
        Risk = percentile of the prediction within the historical (training) distribution of the target.
      </p>
    </div>
  );
}
