import clsx from "clsx";
import { ArrowDown, ArrowRight, CheckCircle2, Circle, Loader2, RotateCcw, XCircle } from "lucide-react";
import type { ReactNode } from "react";
import type { StageState } from "../lib/api";
import { ALGO_COLOR, ALGO_LABEL } from "../lib/format";

type Stages = Record<string, StageState> | undefined;

function StatusIcon({ s }: { s?: string }) {
  if (s === "done") return <CheckCircle2 size={14} className="text-[var(--good)]" aria-label="done" />;
  if (s === "running") return <Loader2 size={14} className="animate-spin text-[var(--series-1)]" aria-label="running" />;
  if (s === "failed") return <XCircle size={14} className="text-[var(--critical)]" aria-label="failed" />;
  return <Circle size={14} className="text-gray-300" aria-label="pending" />;
}

function Node({ title, stage, stages, children, className }: {
  title: string; stage?: string; stages?: Stages; children?: ReactNode; className?: string;
}) {
  const st = stage ? stages?.[stage] : undefined;
  return (
    <div title={st?.detail}
      className={clsx("rounded-lg border bg-white px-3 py-2 text-xs shadow-sm",
        st?.status === "running" && "pulse border-[var(--series-1)]",
        st?.status === "done" && "border-green-300",
        st?.status === "failed" && "border-red-300",
        !st && "border-gray-200", className)}>
      <div className="flex items-center gap-1.5 font-semibold">
        {stage && <StatusIcon s={st?.status} />} {title}
      </div>
      {children}
      {st?.detail && <div className="mt-1 line-clamp-3 text-[11px] leading-snug text-[var(--text-secondary)]">{st.detail}</div>}
    </div>
  );
}

function ModelChip({ algo, trained, selected }: { algo: string; trained?: boolean; selected?: boolean }) {
  return (
    <div className={clsx("flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px]",
      selected ? "border-gray-800 font-semibold" : "border-gray-200", !trained && "opacity-60")}>
      <span className="h-2 w-2 rounded-sm" style={{ background: ALGO_COLOR[algo] }} />
      {ALGO_LABEL[algo]}{selected && " ★"}
    </div>
  );
}

/** Live rendering of the paper's Fig. 2 architecture, coloured by run stage status. */
export default function Architecture({ stages, trained = [], selected, recommended }: {
  stages?: Stages; trained?: string[]; selected?: string; recommended?: string;
}) {
  const chip = (a: string) => <ModelChip key={a} algo={a} trained={!stages || trained.includes(a)} selected={a === selected} />;
  return (
    <div className="space-y-2">
      <div className="grid grid-cols-[1fr_auto_1fr_auto_1fr] items-center gap-2">
        <Node title="Data Preprocessing" stage="preprocessing" stages={stages} />
        <ArrowRight size={16} className="text-gray-400" />
        <Node title="Meta Features" stage="meta_features" stages={stages} />
        <ArrowRight size={16} className="text-gray-400" />
        <Node title="Smart Adaptive Module" stage="adaptive_selection" stages={stages}>
          {recommended && <div className="mt-1 text-[11px]">Recommends: <b>{ALGO_LABEL[recommended]}</b></div>}
        </Node>
      </div>
      <div className="grid grid-cols-[1fr_auto_1fr_auto_1fr] items-center gap-2">
        <div className="flex justify-center"><ArrowDown size={16} className="text-gray-400" /></div>
        <div /><div /><div />
        <div className="flex justify-center"><ArrowDown size={16} className="text-gray-400" /></div>
      </div>
      <Node title="Standardization" stage="standardization" stages={stages} className="w-1/3" />
      <div className="rounded-xl border border-blue-200 bg-blue-50/40 p-2">
        <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
          <span>Model types — choose preferred algorithm</span>
          <span className="flex items-center gap-1 normal-case"><StatusIcon s={stages?.tuning?.status} /> training</span>
        </div>
        <div className="grid grid-cols-3 gap-2">
          <div className="rounded-lg border border-gray-200 bg-white p-2">
            <div className="mb-1 text-[11px] font-semibold text-[var(--text-secondary)]">Ensemble methods</div>
            <div className="flex flex-wrap gap-1">{["random_forest", "gradient_boosting"].map(chip)}</div>
          </div>
          <div className="rounded-lg border border-gray-200 bg-white p-2">
            <div className="mb-1 text-[11px] font-semibold text-[var(--text-secondary)]">Deep learning</div>
            <div className="flex flex-wrap gap-1">{["lstm"].map(chip)}</div>
          </div>
          <div className="rounded-lg border border-gray-200 bg-white p-2">
            <div className="mb-1 text-[11px] font-semibold text-[var(--text-secondary)]">Linear models</div>
            <div className="flex flex-wrap gap-1">{["linear_regression", "elastic_net"].map(chip)}</div>
          </div>
        </div>
      </div>
      <div className="grid grid-cols-4 gap-2">
        <Node title="Callbacks in deep learning" stage={trained.includes("lstm") ? "tuning" : undefined} stages={stages}>
          <div className="mt-1 text-[11px] text-[var(--text-secondary)]">Early Stopping · Model Checkpointing</div>
        </Node>
        <Node title="Model evaluation metrics" stage="evaluation" stages={stages}>
          <div className="mt-1 text-[11px] text-[var(--text-secondary)]">MSE · MAE · R²</div>
        </Node>
        <Node title="Hyperparameter tuning" stage="tuning" stages={stages}>
          <div className="mt-1 text-[11px] text-[var(--text-secondary)]">Grid Search with Cross-Validation</div>
        </Node>
        <Node title="Risk scoring" stage="risk_scoring" stages={stages}>
          <div className="mt-1 text-[11px] text-[var(--text-secondary)]">Percentile calculation</div>
        </Node>
      </div>
      <div className="grid grid-cols-2 gap-2">
        <Node title="Model persistence & versioning" stage="persistence" stages={stages} />
        <Node title="Historical analysis and evaluation" stage="historical_analysis" stages={stages}>
          <div className="mt-1 flex items-center gap-1 text-[11px] text-[var(--text-secondary)]">
            <RotateCcw size={11} /> feeds results back into the meta-knowledge base → next model choice
          </div>
        </Node>
      </div>
    </div>
  );
}
