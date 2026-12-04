"""Build the meta-knowledge base (Fig. 3): for every real dataset, compute meta-features and
run machine-learning experiments with every applicable algorithm and its configurations, then
train the meta-model on the resulting meta-dataset.

Datasets: the OpenML-CTR23 curated regression suite (35 datasets) plus the healthcare,
finance and energy time series in the catalog. Large datasets are subsampled to
KB_MAX_ROWS rows, and the reduced "kb" grids keep the build within a CPU/RAM budget.
The build is resumable: completed datasets are skipped unless force=True.
"""
from __future__ import annotations

import json
import time
import traceback
from typing import Callable

import numpy as np

from ..config import KB_MAX_FEATURES, KB_MAX_ROWS, RAW_DIR
from ..data.catalog import all_specs, load_dataset
from ..evaluation.metrics import regression_metrics
from ..preprocessing.design import build_design
from ..registry import store
from ..tuning.grid import predict, tune_and_fit
from .features import extract_meta_features
from .rules import eligible_algorithms

# OpenML copies of datasets already in the catalog (kept out to avoid duplicate meta-instances)
DUPLICATE_NAMES = {"energy_efficiency"}


def ensure_ctr23_ids() -> list[int]:
    path = RAW_DIR / "ctr23_ids.json"
    if path.exists():
        return json.loads(path.read_text())
    from ..data.sources.openml_src import ctr23_dataset_ids

    ids = ctr23_dataset_ids()
    path.write_text(json.dumps(ids))
    return ids


def kb_dataset_ids() -> list[str]:
    ensure_ctr23_ids()
    return [s.id for s in all_specs() if s.group != "upload"]


def _cap_features(design, df, spec):
    """Limit very wide tables to KB_MAX_FEATURES columns (highest |corr| numeric first)."""
    if design.is_temporal or design.X_tab.shape[1] <= KB_MAX_FEATURES:
        return design, df
    X, y = design.X_tab, design.y
    num = [c for c in design.numeric]
    corr = {c: abs(np.nan_to_num(np.corrcoef(X[c].fillna(X[c].median()), y)[0, 1])) for c in num}
    keep_cat = design.categorical[:20]
    keep_num = sorted(num, key=lambda c: -corr[c])[: KB_MAX_FEATURES - len(keep_cat)]
    keep = keep_num + keep_cat
    design.X_tab = X[keep]
    design.numeric, design.categorical = keep_num, keep_cat
    design.columns = {**design.columns, "numeric": keep_num, "categorical": keep_cat}
    return design, df[[c for c in df.columns if c in keep or c == spec.target]]


def process_dataset(dataset_id: str, grid: str = "kb", echo: Callable[[str], None] = print) -> dict:
    t0 = time.time()
    df, spec = load_dataset(dataset_id)
    if dataset_id.startswith("openml_") and spec.name.lower() in DUPLICATE_NAMES:
        store.upsert_kb_dataset(dataset_id, name=spec.name, domain=spec.domain, source=spec.source,
                                task_type=spec.task_type, status="skipped", error="duplicate of catalog dataset")
        return {"dataset_id": dataset_id, "status": "skipped"}
    design = build_design(df, spec, max_rows=KB_MAX_ROWS, cv_folds=3)
    design, df_mf = _cap_features(design, df, spec)
    mf = extract_meta_features(df_mf, spec, design)
    store.delete_kb_experiments(dataset_id, "kb_build")
    res = {}
    for a in eligible_algorithms(mf):
        r = tune_and_fit(a, design, grid_size=grid)
        m = regression_metrics(design.y[design.test_idx], predict(a, r.estimator, design, design.test_idx))
        store.add_kb_experiment({
            "dataset_id": dataset_id, "algorithm": a, "params": r.best_params, "cv_r2": r.cv_best["r2"],
            "cv_mse": r.cv_best["mse"], "test_r2": m["r2"], "test_mse": m["mse"], "test_mae": m["mae"],
            "test_rmse": m["rmse"], "fit_seconds": r.fit_seconds, "origin": "kb_build", "run_id": None})
        res[a] = m["r2"]
    store.upsert_kb_dataset(dataset_id, name=spec.name, domain=spec.domain, source=spec.source,
                            task_type=spec.task_type, meta_features=mf, n_rows=int(len(design.y)),
                            status="done", error=None)
    best = max(res, key=res.get)
    echo(f"  {dataset_id}: {len(design.y)} samples, best={best} " +
         " ".join(f"{a}={v:.3f}" for a, v in res.items()) + f" ({time.time() - t0:.0f}s)")
    return {"dataset_id": dataset_id, "status": "done", "r2": res}


def build_knowledge_base(dataset_ids: list[str] | None = None, force: bool = False, grid: str = "kb",
                         echo: Callable[[str], None] = print,
                         progress: Callable[[float, str], None] | None = None) -> dict:
    store.init_db()
    ids = dataset_ids or kb_dataset_ids()
    done, failed, skipped = [], [], []
    for i, did in enumerate(ids):
        if progress:
            progress(i / max(len(ids), 1), f"{did} ({i + 1}/{len(ids)})")
        existing = store.get_kb_dataset(did)
        if existing and existing["status"] in ("done", "skipped") and not force:
            skipped.append(did)
            continue
        echo(f"[{i + 1}/{len(ids)}] {did}")
        try:
            r = process_dataset(did, grid=grid, echo=echo)
            (done if r["status"] == "done" else skipped).append(did)
        except Exception as exc:  # keep going; record the failure
            failed.append(did)
            store.upsert_kb_dataset(did, status="failed", error=f"{exc}"[:500])
            echo(f"  FAILED {did}: {exc}\n{traceback.format_exc(limit=2)}")
    from .meta_model import train_meta_model

    if progress:
        progress(0.99, "training meta-model (leave-one-dataset-out evaluation)")
    evaluation = train_meta_model(evaluate=True)
    return {"processed": done, "failed": failed, "skipped": skipped, "evaluation": evaluation}
