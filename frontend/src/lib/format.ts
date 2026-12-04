export const ALGO_ORDER = ["random_forest", "gradient_boosting", "linear_regression", "elastic_net", "lstm"] as const;

export const ALGO_LABEL: Record<string, string> = {
  random_forest: "Random Forest",
  gradient_boosting: "Gradient Boosting",
  linear_regression: "Linear Regression",
  elastic_net: "ElasticNet",
  lstm: "LSTM",
};

export const ALGO_FAMILY: Record<string, string> = {
  random_forest: "Ensemble",
  gradient_boosting: "Ensemble",
  linear_regression: "Linear",
  elastic_net: "Linear",
  lstm: "Deep learning",
};

/** Color follows the entity (algorithm), never its rank — fixed slot per algorithm. */
export const ALGO_COLOR: Record<string, string> = {
  random_forest: "var(--series-1)",
  gradient_boosting: "var(--series-2)",
  linear_regression: "var(--series-3)",
  elastic_net: "var(--series-4)",
  lstm: "var(--series-5)",
};

export const RISK_COLOR: Record<string, string> = {
  Low: "var(--good)",
  Moderate: "var(--warning)",
  High: "var(--serious)",
  Critical: "var(--critical)",
};

export function num(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(2);
  if (a >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return Number(v.toPrecision(digits)).toString();
}

export const pct = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`;

export function when(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function duration(a?: string | null, b?: string | null): string {
  if (!a || !b) return "—";
  const s = (new Date(b).getTime() - new Date(a).getTime()) / 1000;
  if (s < 90) return `${Math.round(s)}s`;
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
}

export const shortDate = (s: string) => (s.length >= 10 ? s.slice(0, 10) : s);
