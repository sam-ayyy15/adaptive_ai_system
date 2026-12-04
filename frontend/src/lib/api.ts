export async function api<T = any>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: init?.body instanceof FormData ? undefined : { "Content-Type": "application/json" },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* keep statusText */
    }
    throw new Error(detail);
  }
  return res.json();
}

export const post = <T = any>(path: string, body?: unknown) =>
  api<T>(path, { method: "POST", body: body instanceof FormData ? body : JSON.stringify(body ?? {}) });

export type Metrics = { mse: number; rmse: number; mae: number; r2: number; n?: number };

export interface DatasetSpec {
  id: string;
  name: string;
  domain: string;
  source: string;
  url: string;
  citation: string;
  target: string;
  task_type: "tabular" | "timeseries";
  description: string;
  time_col: string | null;
  freq: string | null;
  horizon: number;
  window: number;
  exog: string[];
  featured: boolean;
  live: boolean;
  group: string;
  cached: boolean;
  fetched_at: string | null;
  n_rows: number | null;
  n_cols: number | null;
  champion?: { id: string; algorithm: string; test: Metrics; version: number } | null;
  kb_status?: string | null;
}

export interface StageState {
  label: string;
  status: "pending" | "running" | "done" | "failed" | "skipped";
  detail?: string;
}

export interface Run {
  id: string;
  kind: string;
  dataset_id: string | null;
  status: "queued" | "running" | "completed" | "failed";
  stage: string | null;
  message: string | null;
  progress: number;
  config: any;
  stages?: Record<string, StageState>;
  result?: any;
  error?: string | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface ModelRec {
  id: string;
  run_id: string;
  dataset_id: string;
  algorithm: string;
  version: number;
  params: Record<string, unknown>;
  cv: { mse: number; mae: number; r2: number };
  test: Metrics;
  fit_seconds: number;
  is_champion: number;
  data_hash: string;
  created_at: string;
  extra?: any;
}
