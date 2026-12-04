import clsx from "clsx";
import { AlertOctagon, AlertTriangle, CheckCircle2, Circle, HelpCircle, Loader2, XCircle } from "lucide-react";
import { GLOSSARY, GRADE_INFO } from "../lib/plain";
import type { ReactNode } from "react";

export function Card({ title, subtitle, actions, children, className }: {
  title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={clsx("card p-4", className)}>
      {(title || actions) && (
        <header className="mb-3 flex items-start justify-between gap-3">
          <div>
            {title && <h3 className="text-[15px] font-semibold">{title}</h3>}
            {subtitle && <p className="mt-0.5 text-xs text-[var(--text-secondary)]">{subtitle}</p>}
          </div>
          {actions && <div className="flex shrink-0 gap-2">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function StatTile({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="card px-4 py-3">
      <div className="text-xs font-medium text-[var(--text-secondary)]">{label}</div>
      <div className="mt-1 text-2xl font-semibold">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-[var(--text-secondary)]">{hint}</div>}
    </div>
  );
}

export function Badge({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "blue" | "good" | "warn" | "bad" }) {
  const tones = {
    neutral: "bg-gray-100 text-gray-700",
    blue: "bg-blue-50 text-blue-800",
    good: "bg-green-50 text-green-800",
    warn: "bg-amber-50 text-amber-900",
    bad: "bg-red-50 text-red-800",
  };
  return <span className={clsx("inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium", tones[tone])}>{children}</span>;
}

/** Status is never color alone: icon + label. */
export function StatusBadge({ status }: { status: string }) {
  const map: Record<string, { icon: ReactNode; tone: "neutral" | "blue" | "good" | "warn" | "bad"; label: string }> = {
    completed: { icon: <CheckCircle2 size={12} />, tone: "good", label: "Completed" },
    done: { icon: <CheckCircle2 size={12} />, tone: "good", label: "Done" },
    running: { icon: <Loader2 size={12} className="animate-spin" />, tone: "blue", label: "Running" },
    queued: { icon: <Circle size={12} />, tone: "neutral", label: "Queued" },
    failed: { icon: <XCircle size={12} />, tone: "bad", label: "Failed" },
    skipped: { icon: <Circle size={12} />, tone: "neutral", label: "Skipped" },
    pending: { icon: <Circle size={12} />, tone: "neutral", label: "Pending" },
  };
  const m = map[status] ?? { icon: <Circle size={12} />, tone: "neutral" as const, label: status };
  return <Badge tone={m.tone}>{m.icon}{m.label}</Badge>;
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 py-6 text-sm text-[var(--text-secondary)]">
      <Loader2 size={16} className="animate-spin" /> {label ?? "Loading…"}
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-900">
      <AlertTriangle size={16} className="mt-0.5 shrink-0" />
      <span className="whitespace-pre-wrap">{error instanceof Error ? error.message : String(error)}</span>
    </div>
  );
}

export function Tabs<T extends string>({ tabs, value, onChange }: {
  tabs: { key: T; label: string }[]; value: T; onChange: (t: T) => void;
}) {
  return (
    <div className="flex gap-1 border-b border-[var(--grid)]">
      {tabs.map((t) => (
        <button key={t.key} onClick={() => onChange(t.key)}
          className={clsx("-mb-px border-b-2 px-3 py-2 text-sm font-medium",
            value === t.key ? "border-[#1b64be] text-[#1b64be]" : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]")}>
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function ProgressBar({ value }: { value: number }) {
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-gray-100" role="progressbar" aria-valuenow={Math.round(value * 100)}>
      <div className="h-full rounded-full bg-[var(--series-1)] transition-all" style={{ width: `${Math.max(2, value * 100)}%` }} />
    </div>
  );
}

export function AlgoSwatch({ color }: { color: string }) {
  return <span className="inline-block h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: color }} />;
}

export function KV({ items }: { items: [ReactNode, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-sm">
      {items.map(([k, v], i) => (
        <div key={i} className="contents">
          <dt className="text-[var(--text-secondary)]">{k}</dt>
          <dd className="tabular min-w-0 break-words">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** A piece of jargon with a plain-language explanation on hover / focus. */
export function Term({ k, children }: { k: keyof typeof GLOSSARY | string; children: ReactNode }) {
  const text = GLOSSARY[k] ?? "";
  return (
    <span className="group relative inline-flex cursor-help items-center gap-0.5 border-b border-dotted border-[var(--axis)]" tabIndex={0}>
      {children}<HelpCircle size={11} className="text-[var(--text-secondary)]" />
      <span role="tooltip" className="pointer-events-none invisible absolute bottom-full left-0 z-20 mb-1.5 w-64 rounded-lg border border-[var(--border)] bg-white p-2.5 text-xs font-normal leading-relaxed text-[var(--text-primary)] opacity-0 shadow-lg transition group-hover:visible group-hover:opacity-100 group-focus:visible group-focus:opacity-100">
        {text}
      </span>
    </span>
  );
}

/** Plain quality grade: status colour + icon + label, never colour alone. */
export function GradeBadge({ grade }: { grade: string }) {
  const info = GRADE_INFO[grade];
  const color = info?.tone === "good" ? "var(--good)" : info?.tone === "warning" ? "#b7791f" : "var(--critical)";
  const icon = info?.tone === "good" ? <CheckCircle2 size={14} /> : info?.tone === "warning" ? <AlertTriangle size={14} /> : <AlertOctagon size={14} />;
  return (
    <span className="inline-flex items-center gap-1 whitespace-nowrap text-sm font-semibold">
      <span style={{ color }} className="inline-flex">{icon}</span>{grade}
    </span>
  );
}
