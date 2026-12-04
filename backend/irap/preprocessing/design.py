"""Turn a raw dataset into a model-ready design (features, target, split, CV scheme).

* Tabular data  -> raw numeric + categorical features, shuffled hold-out split, KFold CV.
* Time series   -> supervised forecasting frame. Every sample is a forecast *origin* t whose
  label is y[t+h]. Tabular models receive lag/rolling/exogenous/calendar features; the LSTM
  receives the last `window` steps of [target, exogenous...] plus target-time calendar features.
  The split is chronological with a purge gap of h-1 samples, and CV uses TimeSeriesSplit(gap=h-1),
  so no future information leaks into training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import KFold, TimeSeriesSplit, train_test_split

from ..config import CV_FOLDS_TABULAR, CV_FOLDS_TIMESERIES, RANDOM_STATE, TEST_FRACTION
from .profile import column_schema, prepare_tabular


@dataclass
class Design:
    task_type: str
    X_tab: pd.DataFrame
    y: np.ndarray
    numeric: list[str]
    categorical: list[str]
    train_idx: np.ndarray
    test_idx: np.ndarray
    cv: object
    columns: dict = field(default_factory=dict)
    schema: list[dict] = field(default_factory=list)
    X_seq: np.ndarray | None = None
    n_seq_features: int = 0
    seq_channels: list[str] = field(default_factory=list)
    target_times: pd.Series | None = None
    latest: dict | None = None
    info: dict = field(default_factory=dict)

    @property
    def is_temporal(self) -> bool:
        return self.task_type == "timeseries"


# --------------------------------------------------------------------------- calendar helpers
def _uses_business_days(times: pd.Series) -> bool:
    return bool(len(times) > 30 and not times.dt.dayofweek.isin([5, 6]).any())


def step_offset(freq: str | None, business: bool):
    if freq == "W":
        return pd.DateOffset(weeks=1)
    if freq == "h":
        return pd.DateOffset(hours=1)
    if freq == "D":
        return pd.offsets.BDay(1) if business else pd.DateOffset(days=1)
    return pd.DateOffset(days=1)


def calendar_features(times: pd.Series, freq: str | None) -> pd.DataFrame:
    t = pd.to_datetime(times)
    out = pd.DataFrame(index=times.index)
    if freq == "W":
        woy = t.dt.isocalendar().week.astype(float)
        out["cal_woy_sin"] = np.sin(2 * np.pi * woy / 52.18)
        out["cal_woy_cos"] = np.cos(2 * np.pi * woy / 52.18)
    elif freq in ("D", "h"):
        dow = t.dt.dayofweek.astype(float)
        out["cal_dow_sin"] = np.sin(2 * np.pi * dow / 7)
        out["cal_dow_cos"] = np.cos(2 * np.pi * dow / 7)
        out["cal_weekend"] = (dow >= 5).astype(float)
        doy = t.dt.dayofyear.astype(float)
        out["cal_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        out["cal_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        if freq == "h":
            hr = t.dt.hour.astype(float)
            out["cal_hour_sin"] = np.sin(2 * np.pi * hr / 24)
            out["cal_hour_cos"] = np.cos(2 * np.pi * hr / 24)
    return out.astype(float)


# --------------------------------------------------------------------------- time series
def make_supervised(df: pd.DataFrame, spec) -> dict:
    """Frame a time series as supervised learning. Returns all valid origins plus the latest origin."""
    df = df.sort_values(spec.time_col).reset_index(drop=True)
    times = pd.to_datetime(df[spec.time_col])
    business = spec.freq == "D" and _uses_business_days(times)
    y = pd.to_numeric(df[spec.target], errors="coerce").astype(float).interpolate(limit=3)
    exog = [e for e in spec.exog if e in df.columns]
    ex = (df[exog].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
          if exog else pd.DataFrame(index=df.index))
    W, h, n = int(spec.window or 12), int(spec.horizon or 1), len(df)

    seasonal = set()
    if spec.freq == "W":
        seasonal.add(52 - h)
    elif spec.freq == "h":
        seasonal |= {24 - h, 168 - h}
    elif spec.freq == "D" and not business:
        seasonal.add(364 - h)
    lags = sorted({lag for lag in set(range(min(8, W))) | {W - 1} | seasonal if 0 <= lag < n // 3})

    feats = {f"y_lag{lag}": y.shift(lag) for lag in lags}
    feats[f"y_rollmean{W}"] = y.rolling(W).mean()
    feats[f"y_rollstd{W}"] = y.rolling(W).std()
    for e in exog:
        feats[f"{e}_lag0"] = ex[e]
        feats[f"{e}_lag1"] = ex[e].shift(1)
    tab = pd.DataFrame(feats)

    off = step_offset(spec.freq, business)
    target_times = times.shift(-h)
    future = target_times.isna()  # last h origins: target lies beyond the data -> extrapolate calendar
    target_times[future] = times[future].apply(lambda t: t + off * h)
    cal = calendar_features(target_times, spec.freq)
    tab = pd.concat([tab, cal], axis=1)

    # LSTM tensor: window of [target, exog] channels + target-time calendar channels (static)
    channels = pd.concat([y.rename(spec.target), ex], axis=1).ffill().bfill().to_numpy(dtype=np.float32)
    F, S = channels.shape[1], cal.shape[1]
    windows = sliding_window_view(channels, (W, F))[:, 0]  # (n-W+1, W, F), window k -> origin k+W-1
    seq = np.full((n, W, F + S), np.nan, dtype=np.float32)
    seq[W - 1:, :, :F] = windows
    seq[:, :, F:] = cal.to_numpy(dtype=np.float32)[:, None, :]

    label = y.shift(-h)
    min_origin = max(W - 1, max(lags))
    origin_ok = np.arange(n) >= min_origin
    tab_ok = tab.notna().all(axis=1).to_numpy()
    valid = origin_ok & tab_ok & label.notna().to_numpy()
    latest_i = n - 1
    return {
        "X_tab": tab.loc[valid].reset_index(drop=True),
        "X_seq": seq[valid],
        "y": label[valid].to_numpy(dtype=float),
        "origin_times": times[valid].reset_index(drop=True),
        "target_times": target_times[valid].reset_index(drop=True),
        "n_seq_features": F,
        "seq_channels": [spec.target] + exog + list(cal.columns),
        "latest": {
            "X_tab": tab.iloc[[latest_i]].reset_index(drop=True),
            "X_seq": seq[[latest_i]],
            "origin_time": times.iloc[latest_i],
            "target_time": target_times.iloc[latest_i],
            "last_value": float(y.iloc[latest_i]),
        },
        "history": pd.DataFrame({"time": times, "value": y}),
        "lags": lags,
        "business_days": business,
    }


# --------------------------------------------------------------------------- public entry
def build_design(df: pd.DataFrame, spec, max_rows: int | None = None,
                 cv_folds: int | None = None, random_state: int = RANDOM_STATE) -> Design:
    if spec.task_type == "timeseries":
        if max_rows and len(df) > max_rows:
            df = df.iloc[-max_rows:]
        sup = make_supervised(df, spec)
        n, h = len(sup["y"]), int(spec.horizon or 1)
        n_test = max(1, math.ceil(TEST_FRACTION * n))
        n_train = n - n_test - (h - 1)
        if n_train < 30:
            raise ValueError(f"Not enough history for {spec.id}: {n} usable samples")
        X_tab = sup["X_tab"]
        cv = TimeSeriesSplit(n_splits=cv_folds or CV_FOLDS_TIMESERIES, gap=h - 1)
        return Design(
            task_type="timeseries", X_tab=X_tab, y=sup["y"], numeric=list(X_tab.columns), categorical=[],
            train_idx=np.arange(n_train), test_idx=np.arange(n - n_test, n), cv=cv,
            columns={"numeric": list(X_tab.columns), "categorical": [], "datetime": [spec.time_col],
                     "dropped": {}},
            X_seq=sup["X_seq"], n_seq_features=sup["n_seq_features"], seq_channels=sup["seq_channels"],
            target_times=sup["target_times"], latest=sup["latest"],
            info={"window": spec.window, "horizon": h, "lags": sup["lags"], "business_days": sup["business_days"],
                  "n_samples": n, "purge_gap": h - 1, "history": sup["history"]},
        )

    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=random_state)
    X, y, cols = prepare_tabular(df, spec.target)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=TEST_FRACTION, random_state=random_state)
    cv = KFold(n_splits=cv_folds or CV_FOLDS_TABULAR, shuffle=True, random_state=random_state)
    return Design(task_type="tabular", X_tab=X, y=y.to_numpy(dtype=float), numeric=cols["numeric"],
                  categorical=cols["categorical"], train_idx=np.sort(tr), test_idx=np.sort(te), cv=cv,
                  columns=cols, schema=column_schema(X, cols), info={"n_samples": len(y)})
