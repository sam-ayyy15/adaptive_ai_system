"""Historical Analysis and Evaluation (Fig. 2 feedback loop).

Each completed pipeline run is compared with the dataset's previous runs (performance
drift), and its experiment results are written back into the meta-knowledge base so that the
meta-model, and therefore the next model choice, learns from history.
"""
from __future__ import annotations

import numpy as np

from ..registry import store

R2_DROP = 0.10      # absolute drop in hold-out R² that flags degradation
RMSE_RISE = 0.25    # relative RMSE increase that flags degradation


def dataset_history(dataset_id: str) -> list[dict]:
    """The selected model of every completed run (lowest cross-validated MSE, exactly as the pipeline
    chooses), oldest first. Using the best *test* score here would track a model that was never deployed."""
    models = store.list_models(dataset_id=dataset_id)
    by_run: dict[str, dict] = {}
    for m in models:
        cv_mse = (m.get("cv") or {}).get("mse")
        if (m.get("test") or {}).get("r2") is None or cv_mse is None:
            continue
        cur = by_run.get(m["run_id"])
        if cur is None or cv_mse < cur["cv"]["mse"]:
            by_run[m["run_id"]] = m
    hist = sorted(by_run.values(), key=lambda m: m["created_at"])
    return [{"run_id": m["run_id"], "created_at": m["created_at"], "best_algorithm": m["algorithm"],
             "model_id": m["id"], "data_hash": m["data_hash"], **{k: m["test"][k] for k in ("r2", "rmse", "mae", "mse")}}
            for m in hist]


def drift_check(dataset_id: str, run_id: str) -> dict:
    hist = dataset_history(dataset_id)
    current = next((h for h in hist if h["run_id"] == run_id), None)
    previous = [h for h in hist if h["run_id"] != run_id and h["created_at"] <= (current or {}).get("created_at", "~")]
    if current is None or not previous:
        return {"status": "baseline", "message": "First evaluated run for this dataset — baseline recorded.",
                "previous_runs": len(previous)}
    med_r2 = float(np.median([p["r2"] for p in previous]))
    med_rmse = float(np.median([p["rmse"] for p in previous]))
    d_r2 = current["r2"] - med_r2
    rel_rmse = (current["rmse"] - med_rmse) / (abs(med_rmse) + 1e-12)
    degraded = d_r2 < -R2_DROP or rel_rmse > RMSE_RISE
    improved = d_r2 > 0.02 and rel_rmse < 0
    status = "degraded" if degraded else ("improved" if improved else "stable")
    data_changed = any(p["data_hash"] != current["data_hash"] for p in previous)
    msg = (f"Hold-out R² {current['r2']:.3f} vs historical median {med_r2:.3f} (Δ {d_r2:+.3f}); "
           f"RMSE {rel_rmse:+.1%} vs median.")
    if degraded:
        msg += " Performance degraded — possible concept drift; consider retraining on recent data."
    if data_changed:
        msg += " The underlying data changed since earlier runs (new observations)."
    return {"status": status, "message": msg, "delta_r2": d_r2, "relative_rmse_change": rel_rmse,
            "historical_median_r2": med_r2, "previous_runs": len(previous), "data_changed": data_changed}


def feed_knowledge_base(dataset_id: str, spec, meta_features: dict, n_rows: int, run_id: str,
                        leaderboard: list[dict]) -> None:
    store.upsert_kb_dataset(dataset_id, name=spec.name, domain=spec.domain, source=spec.source,
                            task_type=spec.task_type, meta_features=meta_features, n_rows=n_rows,
                            status="done", error=None)
    for row in leaderboard:
        store.add_kb_experiment({
            "dataset_id": dataset_id, "algorithm": row["algorithm"], "params": row["best_params"],
            "cv_r2": row["cv"]["r2"], "cv_mse": row["cv"]["mse"], "test_r2": row["test"]["r2"],
            "test_mse": row["test"]["mse"], "test_mae": row["test"]["mae"], "test_rmse": row["test"]["rmse"],
            "fit_seconds": row["fit_seconds"], "origin": "user_run", "run_id": run_id})
