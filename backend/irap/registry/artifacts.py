"""Model persistence (Sec. V-F): save / load trained models for reuse and deployment."""
from __future__ import annotations

from pathlib import Path

import joblib

from ..config import MODELS_DIR


def model_dir(model_id: str) -> Path:
    d = MODELS_DIR / model_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_model(model_id: str, bundle: dict, explain: dict | None = None) -> Path:
    d = model_dir(model_id)
    est = bundle["estimator"]
    if bundle["algorithm"] == "lstm":
        est.save(d)  # writes lstm_model.keras; wrapper pickles without the keras graph
    joblib.dump(bundle, d / "model.joblib", compress=3)
    if explain is not None:
        joblib.dump(explain, d / "explain.joblib", compress=3)
    return d


_cache: dict[str, dict] = {}


def load_model(model_id: str) -> dict:
    if model_id in _cache:
        return _cache[model_id]
    d = MODELS_DIR / model_id
    bundle = joblib.load(d / "model.joblib")
    if bundle["algorithm"] == "lstm":
        bundle["estimator"].checkpoint_file_ = str(d / "lstm_model.keras")
        bundle["estimator"].model_ = None
    if len(_cache) > 8:
        _cache.pop(next(iter(_cache)))
    _cache[model_id] = bundle
    return bundle


def load_explain(model_id: str) -> dict | None:
    p = MODELS_DIR / model_id / "explain.joblib"
    return joblib.load(p) if p.exists() else None
