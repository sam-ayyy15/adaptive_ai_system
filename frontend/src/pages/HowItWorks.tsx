import { BarChart3, Brain, Database, Gauge, History, ShieldCheck, Sparkles, Trophy, Wrench } from "lucide-react";
import type { ReactNode } from "react";
import { Card } from "../components/ui";
import { useMode } from "../lib/mode";

const STEPS: { icon: ReactNode; title: string; text: string; paper: string }[] = [
  { icon: <Database size={18} />, title: "Collect real data",
    text: "Pulls the latest figures from public sources: CDC flu reports, Yahoo Finance prices, German grid load with weather, UCI and OpenML research datasets. Nothing is made up.",
    paper: "Data input" },
  { icon: <Wrench size={18} />, title: "Clean and prepare it",
    text: "Fills gaps, turns categories (like a neighbourhood name) into numbers and puts every input on the same scale. For time series it also adds \"what happened last week, last year\" as inputs.",
    paper: "Data Preprocessing · Standardization" },
  { icon: <Sparkles size={18} />, title: "Size up the data and suggest models",
    text: "Measures 24 traits of the data (how big, how seasonal, how strongly the inputs move together) and suggests which models suit it, based on what worked on 61 earlier real datasets.",
    paper: "Meta Features → Smart Adaptive Module (Fig. 3 meta-engine)" },
  { icon: <Brain size={18} />, title: "Train and tune five models",
    text: "Random Forest, Gradient Boosting, Linear Regression, ElasticNet and an LSTM neural network. Each tries many settings, and every setting is scored only on slices of the past it was not trained on. The neural network stops early when it stops improving.",
    paper: "Model types · Grid Search with Cross-Validation · Early Stopping & Checkpointing" },
  { icon: <Trophy size={18} />, title: "Pick the winner fairly",
    text: "The model with the best score on those held-back slices becomes the \"champion\". It then sits a final exam on the most recent data, which no model ever saw, and is compared with a simple guess.",
    paper: "Model Evaluation Metrics (MSE, MAE, R²) · Model persistence & versioning" },
  { icon: <Gauge size={18} />, title: "Forecast and score the risk",
    text: "Predicts the next value and ranks it against history: higher than 90% of past values is Critical, 75–90% High, 50–75% Moderate. It also gives a likely range built from its own past errors.",
    paper: "Risk Scoring → Percentile Calculation" },
  { icon: <History size={18} />, title: "Remember and improve",
    text: "Every run and model version is saved, so the champion can be rolled back. If a new model does worse than earlier ones, it warns about drift. Results feed back into step 3 to improve future suggestions.",
    paper: "Historical Analysis & Evaluation (feedback loop)" },
];

export default function HowItWorks() {
  const { technical } = useMode();
  return (
    <div className="mx-auto max-w-[1000px] space-y-6">
      <header>
        <h1 className="text-2xl font-bold">How it works</h1>
        <p className="mt-1 text-[15px] text-[var(--text-secondary)]">
          The pipeline from the paper (Fig. 2), in seven everyday steps. Small grey labels name the matching box in the paper.
        </p>
      </header>

      <ol className="relative space-y-3 border-l-2 border-[var(--grid)] pl-6">
        {STEPS.map((s, i) => (
          <li key={s.title} className="card relative p-4">
            <span className="absolute -left-[38px] top-4 flex h-7 w-7 items-center justify-center rounded-full border-2 border-white bg-[#1b64be] text-xs font-bold text-white">{i + 1}</span>
            <div className="flex items-center gap-2 font-semibold"><span className="text-[#1b64be]">{s.icon}</span>{s.title}</div>
            <p className="mt-1 text-sm leading-relaxed">{s.text}</p>
            <div className="mt-2 inline-block rounded bg-[#f6f7f9] px-2 py-0.5 text-[11px] text-[var(--text-secondary)]">Paper: {s.paper}</div>
          </li>
        ))}
      </ol>

      <Card title={<span className="flex items-center gap-2"><ShieldCheck size={17} /> Three checks that keep the numbers honest</span>}>
        <ul className="space-y-2 text-sm leading-relaxed">
          <li><b>Tested on the future, never on the past it learned from.</b> For time series the last 20% of the timeline is locked away until the final exam.</li>
          <li><b>Compared with a simple guess.</b> Every forecast is checked against "next value = latest value". A model that cannot beat it is reported as such.</li>
          <li><b>Ranges are checked.</b> A "90% likely range" is tested on past cases it was not built from, separately for high-risk and normal periods, and a warning is shown if it misses too often.</li>
        </ul>
      </Card>

      <Card title={<span className="flex items-center gap-2"><BarChart3 size={17} /> Where to look</span>}>
        <ul className="space-y-1.5 text-sm">
          <li><b>Flu Surge Warning</b>: the whole pipeline applied to one real problem, written for a hospital planner.</li>
          <li><b>Datasets</b>: open any question to see its forecast, which model won, and the data.</li>
          <li>{technical
            ? <><b>Pipeline runs, Meta-learning, Technical overview</b>: the full technical detail (now visible in the menu).</>
            : <>Turn on <b>Technical details</b> at the bottom of the menu to see pipeline runs, the meta-learning engine and all metrics.</>}</li>
        </ul>
      </Card>
    </div>
  );
}
