"""Deployment / inference: forecasts and predictions from persisted (champion) models,
with risk scoring, plus the Fig. 1 bootstrap-ensemble explanation for Random Forest."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data.catalog import load_dataset
from .preprocessing.design import make_supervised
from .registry import artifacts, store
from .risk import scoring


def _resolve(dataset_id: str | None, model_id: str | None) -> dict:
    if model_id:
        m = store.get_model(model_id)
    else:
        m = store.get_champion(dataset_id)
    if m is None:
        raise LookupError("No trained model found — run the pipeline for this dataset first.")
    return m


def forecast(dataset_id: str, model_id: str | None = None, refresh: bool = False) -> dict:
    m = _resolve(dataset_id, model_id)
    bundle = artifacts.load_model(m["id"])
    df, spec = load_dataset(m["dataset_id"], refresh=refresh)
    if spec.task_type != "timeseries":
        raise ValueError("Forecasting is only available for time-series datasets; use /predict with inputs.")
    sup = make_supervised(df, spec)
    latest = sup["latest"]
    X = latest["X_seq"] if m["algorithm"] == "lstm" else latest["X_tab"][bundle["feature_columns"]]
    pred = float(np.ravel(bundle["estimator"].predict(X))[0])
    risk = scoring.score(pred, bundle["risk"]["profile"], bundle["risk"]["residual_quantiles"])
    hist = sup["history"].tail(max(3 * int(spec.window or 12), 120))
    return {
        "model_id": m["id"], "algorithm": m["algorithm"], "version": m["version"], "dataset_id": m["dataset_id"],
        "target": spec.target, "horizon": spec.horizon, "freq": spec.freq,
        "origin_time": str(latest["origin_time"])[:19], "target_time": str(latest["target_time"])[:19],
        "last_observed": latest["last_value"], **risk,
        "history": {"x": [str(t)[:19] for t in hist["time"]], "y": hist["value"].round(6).tolist()},
        "data_refreshed": refresh, "data_last_timestamp": str(sup["history"]["time"].iloc[-1])[:19],
    }


def predict_tabular(dataset_id: str, inputs: dict, model_id: str | None = None) -> dict:
    m = _resolve(dataset_id, model_id)
    bundle = artifacts.load_model(m["id"])
    if bundle["task_type"] != "tabular":
        raise ValueError("This model forecasts a time series; use the forecast endpoint.")
    # a field left empty gets the same "typical" value the UI shows (training median / most frequent category),
    # so an API call with partial inputs describes a typical case, not an "unknown category" one
    full = m if m.get("extra") else (store.get_model(m["id"]) or {})
    typical = {s["name"]: s.get("default") for s in (full.get("extra") or {}).get("schema", [])}
    row, filled = {}, []
    for col in bundle["feature_columns"]:
        v = inputs.get(col)
        if v in (None, "") and typical.get(col) not in (None, ""):
            v = typical[col]
            filled.append(col)
        if col in bundle["categorical"]:
            row[col] = "__missing__" if v in (None, "") else str(v)
        else:
            row[col] = np.nan if v in (None, "") else float(v)
    X = pd.DataFrame([row], columns=bundle["feature_columns"])
    for c in bundle["categorical"]:
        X[c] = X[c].astype(object)
    pred = float(bundle["estimator"].predict(X)[0])
    return {"model_id": m["id"], "algorithm": m["algorithm"], "version": m["version"], "target": bundle["target"],
            "filled_with_typical": filled,
            **scoring.score(pred, bundle["risk"]["profile"], bundle["risk"]["residual_quantiles"])}


def rf_explain(model_id: str, row: int = 0) -> dict:
    """Fig. 1: bootstrap sample models -> individual predictions -> averaged final prediction."""
    m = store.get_model(model_id)
    if m is None or m["algorithm"] != "random_forest":
        raise ValueError("Bootstrap-ensemble explanation is available for Random Forest models only.")
    bundle = artifacts.load_model(model_id)
    ex = artifacts.load_explain(model_id)
    if ex is None:
        raise LookupError("No explanation sample stored for this model.")
    row = int(np.clip(row, 0, len(ex["X"]) - 1))
    pipe = bundle["estimator"]
    Xt = pipe[:-1].transform(ex["X"].iloc[[row]])
    rf = pipe[-1]
    tree_preds = [float(t.predict(Xt)[0]) for t in rf.estimators_]
    return {"model_id": model_id, "row": row, "n_rows": len(ex["X"]), "x_label": str(ex["x_axis"][row]),
            "n_estimators": len(tree_preds), "bootstrap": bool(rf.bootstrap),
            "tree_predictions": tree_preds, "average": float(np.mean(tree_preds)),
            "rf_prediction": float(rf.predict(Xt)[0]), "actual": float(ex["y"][row]),
            "spread": {"p5": float(np.percentile(tree_preds, 5)), "p95": float(np.percentile(tree_preds, 95)),
                       "std": float(np.std(tree_preds))}}
