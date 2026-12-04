"""REST API for the Intelligent Regression Analytics Pipeline (deployment layer)."""
from __future__ import annotations

import io
import json
import os
import re
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import jobs, serving
from ..config import ALGORITHM_FAMILY, ALGORITHM_LABELS, ALGORITHMS, RISK_BANDS, ROOT, UPLOAD_DIR
from ..data.catalog import all_specs, get_spec, load_dataset
from ..evaluation.metrics import persistence_baseline
from ..history.analysis import dataset_history, drift_check
from ..meta.meta_model import build_meta_dataset, load_meta_model
from ..models.repository import GRIDS
from ..pipeline import STAGES
from ..registry import store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.init_db()
    store.fail_stale_runs()
    yield
    jobs.shutdown()


app = FastAPI(title="Intelligent Regression Analytics Pipeline", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def _json_frame(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _not_found(e: Exception):
    raise HTTPException(status_code=404, detail=str(e))


# ------------------------------------------------------------------ meta / system
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/system")
def system():
    return {
        "stages": [{"key": k, "label": lbl} for k, lbl in STAGES],
        "algorithms": [{"key": a, "label": ALGORITHM_LABELS[a], "family": ALGORITHM_FAMILY[a]} for a in ALGORITHMS],
        "grids": GRIDS, "risk_bands": [{"from": lo, "to": min(hi, 100), "label": n} for lo, hi, n in RISK_BANDS],
    }


@app.get("/api/overview")
def overview():
    specs = all_specs(include_kb_only=False)
    runs = store.list_runs(limit=10, kind="pipeline")
    models = store.list_models()
    kb = store.list_kb_datasets()
    mm = store.latest_meta_model()
    champions = [m for m in models if m["is_champion"]]
    return {
        "n_datasets": len(specs), "n_runs": len(store.list_runs(limit=100000, kind="pipeline")),
        "n_models": len(models), "n_kb_datasets": sum(1 for d in kb if d["status"] == "done"),
        "n_kb_experiments": len(store.list_kb_experiments()),
        "meta_model": {"created_at": mm["created_at"], "n_instances": mm["n_instances"],
                       "strategies": (mm["evaluation"] or {}).get("strategies")} if mm else None,
        "recent_runs": runs, "champions": champions,
    }


# ------------------------------------------------------------------ datasets
def _grade(r2: float | None) -> str:
    """Plain-language quality grade from hold-out R² (share of the variation the model explains)."""
    if r2 is None:
        return "Not trained"
    return "Excellent" if r2 >= 0.9 else "Good" if r2 >= 0.7 else "Fair" if r2 >= 0.3 else "Hard to predict"


@app.get("/api/summary")
def summary():
    """One plain-language result row per featured dataset (for the simple dashboard)."""
    out = []
    for spec in all_specs(include_kb_only=False):
        champ = store.get_champion(spec.id)
        row = {"id": spec.id, "name": spec.name, "domain": spec.domain, "task_type": spec.task_type,
               "target": spec.target, "source": spec.source, "live": spec.live, "champion": None}
        if champ:
            m = store.get_model(champ["id"]) or {}
            extra = m.get("extra") or {}
            r2 = (champ.get("test") or {}).get("r2")
            row["champion"] = {"id": champ["id"], "algorithm": champ["algorithm"], "label": ALGORITHM_LABELS[champ["algorithm"]],
                               "version": champ["version"], "r2": r2, "mae": (champ.get("test") or {}).get("mae"),
                               "grade": _grade(r2), "trained_at": champ.get("created_at"), "run_id": champ.get("run_id")}
            p = extra.get("predictions")
            if spec.task_type == "timeseries" and p:
                b = persistence_baseline(p["actual"], p["predicted"], extra.get("horizon") or 1)
                row["vs_naive"] = b["mae_improvement"] if b else None
            runs = [r for r in store.list_runs(spec.id, kind="pipeline") if r["status"] == "completed"]
            run = store.get_run(champ["run_id"]) if champ.get("run_id") else None
            if run and run.get("result"):
                row["models"] = [{"algorithm": x["algorithm"], "label": x["label"], "r2": x["test"]["r2"],
                                  "mae": x["test"]["mae"], "selected": x.get("selected", False)}
                                 for x in run["result"]["leaderboard"]]
            row["n_runs"] = len(runs)
        out.append(row)
    return out


@app.get("/api/datasets")
def datasets(all: bool = False):
    champions = {m["dataset_id"]: m for m in store.list_models() if m["is_champion"]}
    kb = {d["dataset_id"]: d["status"] for d in store.list_kb_datasets()}
    out = []
    for s in all_specs(include_kb_only=all):
        d = s.public()
        c = champions.get(s.id)
        d["champion"] = {"id": c["id"], "algorithm": c["algorithm"], "test": c["test"], "version": c["version"]} if c else None
        d["kb_status"] = kb.get(s.id)
        out.append(d)
    return out


@app.get("/api/datasets/{dataset_id}")
def dataset(dataset_id: str):
    try:
        return get_spec(dataset_id).public()
    except KeyError as e:
        _not_found(e)


@app.post("/api/datasets/{dataset_id}/refresh")
def refresh_dataset(dataset_id: str):
    try:
        df, spec = load_dataset(dataset_id, refresh=True)
    except KeyError as e:
        _not_found(e)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Fetching from {get_spec(dataset_id).source} failed: {e}")
    _profile_cached.cache_clear()
    return spec.public()


@app.get("/api/datasets/{dataset_id}/preview")
def preview(dataset_id: str, rows: int = 25):
    try:
        df, spec = load_dataset(dataset_id)
    except KeyError as e:
        _not_found(e)
    cols = []
    for c in df.columns:
        s = df[c]
        info = {"name": c, "dtype": str(s.dtype), "missing": int(s.isna().sum()), "unique": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            info.update({"mean": float(s.mean()) if s.notna().any() else None,
                         "min": float(s.min()) if s.notna().any() else None,
                         "max": float(s.max()) if s.notna().any() else None})
        cols.append(info)
    series = None
    if spec.time_col:
        step = max(1, len(df) // 1500)
        sub = df.iloc[::step]
        series = {"x": sub[spec.time_col].astype(str).str[:19].tolist(),
                  "y": pd.to_numeric(sub[spec.target], errors="coerce").round(6).tolist()}
    else:
        y = pd.to_numeric(df[spec.target], errors="coerce").dropna()
        counts, edges = np.histogram(y, bins=30)
        series = {"histogram": {"counts": counts.tolist(), "edges": edges.tolist()}}
    return {"spec": spec.public(), "shape": list(df.shape), "columns": cols,
            "head": _json_frame(df.tail(rows) if spec.time_col else df.head(rows)), "target_series": series}


@lru_cache(maxsize=32)
def _profile_cached(dataset_id: str, fetched_at: str | None):
    from ..meta.adaptive import recommend
    from ..meta.features import extract_meta_features
    from ..meta.rules import evaluate_rules
    from ..preprocessing.design import build_design

    df, spec = load_dataset(dataset_id)
    d = build_design(df, spec)
    mf = extract_meta_features(df, spec, d)
    return {"dataset_id": dataset_id, "meta_features": mf, "columns": {k: v for k, v in d.columns.items()},
            "n_samples": len(d.y), "n_design_features": d.X_tab.shape[1], "task_type": d.task_type,
            "design_info": {k: v for k, v in d.info.items() if k != "history"},
            "rules": evaluate_rules(mf), "recommendation": recommend(mf, dataset_id)}


@app.get("/api/datasets/{dataset_id}/profile")
def profile(dataset_id: str):
    try:
        spec = get_spec(dataset_id)
    except KeyError as e:
        _not_found(e)
    side = spec.public()
    try:
        out = dict(_profile_cached(dataset_id, side.get("fetched_at")))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Profiling failed: {e}")
    # recommendation depends on the current meta-model, so recompute it cheaply
    from ..meta.adaptive import recommend

    out["recommendation"] = recommend(out["meta_features"], dataset_id)
    return out


@app.post("/api/datasets/upload")
async def upload(file: UploadFile = File(...), name: str = Form(...), target: str = Form(...),
                 time_col: str = Form(""), freq: str = Form(""), horizon: int = Form(1), window: int = Form(24),
                 domain: str = Form("User upload"), description: str = Form("")):
    raw = await file.read()
    if len(raw) > 50 * 1024 * 1024:
        raise HTTPException(413, "File larger than 50 MB")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")
    if target not in df.columns:
        raise HTTPException(400, f"Target column '{target}' not in CSV columns {list(df.columns)[:30]}")
    if pd.to_numeric(df[target], errors="coerce").notna().mean() < 0.9:
        raise HTTPException(400, f"Target column '{target}' must be numeric for regression")
    if len(df) < 50:
        raise HTTPException(400, "Need at least 50 rows")
    if time_col:
        if time_col not in df.columns:
            raise HTTPException(400, f"Time column '{time_col}' not found")
        if pd.to_datetime(df[time_col], errors="coerce").notna().mean() < 0.95:
            raise HTTPException(400, f"Time column '{time_col}' is not parseable as dates")
        if freq not in ("W", "D", "h"):
            raise HTTPException(400, "freq must be one of W, D, h for time series")
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "dataset"
    did = f"upload_{slug}"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOAD_DIR / f"{did}.csv").write_bytes(raw)
    exog = [c for c in df.columns if c not in (target, time_col) and pd.api.types.is_numeric_dtype(df[c])] \
        if time_col else []
    meta = {"id": did, "name": name, "file": f"{did}.csv", "target": target, "time_col": time_col or None,
            "freq": freq or None, "horizon": horizon, "window": window, "exog": exog[:20], "domain": domain,
            "description": description}
    (UPLOAD_DIR / f"{did}.json").write_text(json.dumps(meta, indent=2))
    return get_spec(did).public()


# ------------------------------------------------------------------ runs (pipeline jobs)
class RunRequest(BaseModel):
    dataset_id: str
    algorithms: list[str] | str = "all"
    grid: str = "full"
    refresh: bool = False


@app.post("/api/runs")
def create_run(req: RunRequest):
    try:
        get_spec(req.dataset_id)
    except KeyError as e:
        _not_found(e)
    if req.grid not in GRIDS:
        raise HTTPException(400, f"grid must be one of {list(GRIDS)}")
    return jobs.submit_pipeline(req.dataset_id, req.algorithms, req.grid, req.refresh)


@app.get("/api/runs")
def runs(dataset_id: str | None = None, kind: str | None = None, limit: int = 100):
    return store.list_runs(dataset_id, limit=limit, kind=kind)


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404, "run not found")
    res = r.get("result") or {}
    if res and res.get("task_type") == "timeseries" and "baseline" not in res:
        # runs completed before the baseline was added: compute it from the selected model's stored predictions
        m = store.get_model(res["best_model_id"])
        p = (m or {}).get("extra", {}).get("predictions")
        if p:
            res["baseline"] = persistence_baseline(p["actual"], p["predicted"], (m["extra"].get("horizon") or 1))
    return r


# ------------------------------------------------------------------ models
@app.get("/api/models")
def models(dataset_id: str | None = None, run_id: str | None = None):
    return store.list_models(dataset_id, run_id)


@app.get("/api/models/{model_id}")
def model(model_id: str):
    m = store.get_model(model_id)
    if not m:
        raise HTTPException(404, "model not found")
    return m


@app.post("/api/models/{model_id}/promote")
def promote(model_id: str):
    try:
        return store.set_champion(model_id)
    except KeyError:
        raise HTTPException(404, "model not found")


@app.get("/api/models/{model_id}/rf-explain")
def rf_explain(model_id: str, row: int = 0):
    try:
        return serving.rf_explain(model_id, row)
    except (ValueError, LookupError) as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------------ inference
@app.get("/api/forecast/{dataset_id}")
def forecast(dataset_id: str, model_id: str | None = None, refresh: bool = False):
    try:
        return serving.forecast(dataset_id, model_id, refresh)
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/usecases/flu-surge")
def flu_surge(refresh: bool = False):
    """Use case: Flu-Surge Early Warning bulletin for hospital capacity planning (CDC ILINet)."""
    from ..usecases.flu import bulletin

    try:
        return bulletin(refresh=refresh)
    except LookupError as e:
        raise HTTPException(404, str(e))


class PredictRequest(BaseModel):
    inputs: dict
    model_id: str | None = None


@app.post("/api/predict/{dataset_id}")
def predict(dataset_id: str, req: PredictRequest):
    try:
        return serving.predict_tabular(dataset_id, req.inputs, req.model_id)
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------------ history
@app.get("/api/history/{dataset_id}")
def history(dataset_id: str):
    hist = dataset_history(dataset_id)
    drift = drift_check(dataset_id, hist[-1]["run_id"]) if hist else None
    return {"dataset_id": dataset_id, "runs": hist, "drift": drift,
            "models": store.list_models(dataset_id=dataset_id)}


# ------------------------------------------------------------------ meta-knowledge base
@app.get("/api/meta/kb")
def meta_kb():
    md = build_meta_dataset()
    kb = store.list_kb_datasets()
    return {"meta_dataset": md["table"], "datasets": [{k: v for k, v in d.items() if k != "meta_features"} for d in kb],
            "n_experiments": len(store.list_kb_experiments())}


@app.get("/api/meta/model")
def meta_model():
    latest = store.latest_meta_model()
    bundle = load_meta_model()
    history_ = store.list_meta_models()
    full_eval = next((h["evaluation"] for h in history_ if (h["evaluation"] or {}).get("strategies")), None)
    return {"latest": latest, "evaluation": full_eval, "loaded": bundle is not None,
            "n_instances": bundle["n_instances"] if bundle else 0,
            "versions": [{"id": h["id"], "created_at": h["created_at"], "n_instances": h["n_instances"]}
                         for h in history_]}


class KBRequest(BaseModel):
    force: bool = False
    only: list[str] | None = None


@app.post("/api/meta/build")
def meta_build(req: KBRequest):
    return jobs.submit_kb_build(req.force, req.only)


@app.post("/api/meta/retrain")
def meta_retrain():
    return jobs.submit_meta_retrain()


# ------------------------------------------------------------------ static frontend (production build)
_DIST = Path(os.getenv("IRAP_FRONTEND_DIST", ROOT / "frontend" / "dist"))
if _DIST.exists():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = _DIST / path
        return FileResponse(f if path and f.is_file() else _DIST / "index.html")
