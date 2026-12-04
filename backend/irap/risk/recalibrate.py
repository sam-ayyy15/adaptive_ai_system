"""Recompute risk calibration (intervals + reference period) for already-trained models.

The hold-out predictions of every model are stored, so the interval method can be upgraded
without retraining: the new calibration is written to the registry row and the model bundle.
"""
from __future__ import annotations

import joblib
import pandas as pd

from ..config import MODELS_DIR
from ..data.catalog import get_spec, load_dataset
from ..preprocessing.design import build_design
from ..registry import artifacts, store
from . import scoring


def _reference_period(dataset_id: str, first_test_time: str, cache: dict) -> list[str] | None:
    spec = get_spec(dataset_id)
    if spec.task_type != "timeseries":
        return None
    if dataset_id not in cache:
        df, spec = load_dataset(dataset_id)
        cache[dataset_id] = build_design(df, spec).target_times.reset_index(drop=True)
    tt = cache[dataset_id]
    pos = int((tt < pd.Timestamp(first_test_time)).sum())  # index of the first test target
    last_train = pos - int(spec.horizon or 1)              # purge gap of h-1 samples before the test block
    return [str(tt.iloc[0])[:10], str(tt.iloc[max(last_train, 0)])[:10]]


def recalibrate_all(echo=print) -> int:
    cache: dict = {}
    n = 0
    for light in store.list_models():
        m = store.get_model(light["id"])
        extra = m.get("extra") or {}
        p, risk = extra.get("predictions"), extra.get("risk")
        if not p or not risk:
            continue
        cal = scoring.calibrate_intervals(p["actual"], p["predicted"], risk["profile"])
        try:
            ref = _reference_period(m["dataset_id"], str(p["x"][0]), cache)
        except Exception:  # dataset no longer loadable -> keep the model usable without a reference period
            ref = None
        new_risk = {"profile": risk["profile"], "reference_period": ref, "residual_quantiles": cal}
        extra["risk"] = new_risk
        store.update_model(m["id"], extra=extra)
        path = MODELS_DIR / m["id"] / "model.joblib"
        if path.exists():
            bundle = joblib.load(path)
            bundle["risk"] = new_risk
            joblib.dump(bundle, path, compress=3)
        artifacts._cache.pop(m["id"], None)
        vc = cal["validated_coverage"]
        echo(f"{m['id']}: validated 90% coverage overall {vc['overall']}% | elevated {vc['elevated']}% | normal {vc['normal']}%"
             f"  (old fixed-width: elevated {cal['validated_coverage_fixed_width']['elevated']}%)")
        n += 1
    return n
