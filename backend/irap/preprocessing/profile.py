"""Automated data profiling: infer column roles for heterogeneous tabular data."""
from __future__ import annotations

import numpy as np
import pandas as pd

ID_NAMES = {"id", "index", "unnamed: 0", "row_id", "rowid"}


def infer_columns(df: pd.DataFrame, target: str, time_col: str | None = None) -> dict:
    """Classify every non-target column as numeric / categorical / datetime / dropped."""
    numeric, categorical, datetime_cols, dropped = [], [], [], {}
    n = len(df)
    for col in df.columns:
        if col in (target, time_col):
            continue
        s = df[col]
        nunique = s.nunique(dropna=True)
        if nunique <= 1:
            dropped[col] = "constant column"
        elif pd.api.types.is_datetime64_any_dtype(s):
            datetime_cols.append(col)
        elif pd.api.types.is_bool_dtype(s):
            numeric.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            if col.strip().lower() in ID_NAMES or (
                    pd.api.types.is_integer_dtype(s) and nunique == n and n > 50 and s.is_monotonic_increasing):
                dropped[col] = "row identifier"
            else:
                numeric.append(col)
        else:
            if nunique > 50 and nunique > 0.5 * n:
                dropped[col] = "high-cardinality text / identifier"
            else:
                categorical.append(col)
    return {"numeric": numeric, "categorical": categorical, "datetime": datetime_cols, "dropped": dropped}


def prepare_tabular(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Return model-ready raw feature frame X (numeric + categorical), y and the column roles."""
    df = df[pd.to_numeric(df[target], errors="coerce").notna()].reset_index(drop=True)
    y = pd.to_numeric(df[target]).astype(float)
    cols = infer_columns(df, target)
    X = pd.DataFrame(index=df.index)
    for c in cols["numeric"]:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    for c in cols["datetime"]:  # expand dates into numeric calendar features
        d = pd.to_datetime(df[c])
        X[f"{c}_year"], X[f"{c}_month"], X[f"{c}_dow"] = d.dt.year, d.dt.month, d.dt.dayofweek
        cols["numeric"] += [f"{c}_year", f"{c}_month", f"{c}_dow"]
    for c in cols["categorical"]:
        s = df[c].astype(object)
        X[c] = s.where(pd.notna(s), "__missing__").astype(str).astype(object)
    return X, y, cols


def column_schema(X: pd.DataFrame, cols: dict) -> list[dict]:
    """Describe input features for prediction forms in the UI."""
    schema = []
    for c in X.columns:
        if c in cols["categorical"]:
            vc = X[c].value_counts()
            schema.append({"name": c, "type": "categorical", "options": [str(v) for v in vc.index[:50]],
                           "default": str(vc.index[0])})
        else:
            s = X[c].dropna()
            schema.append({"name": c, "type": "numeric",
                           "min": float(s.min()) if len(s) else None, "max": float(s.max()) if len(s) else None,
                           "default": float(s.median()) if len(s) else 0.0})
    return schema
