"""European grid load from the Fraunhofer ISE Energy-Charts public API.

Source: https://api.energy-charts.info  (public_power endpoint, no key required).
Data are real measured national electricity load (ENTSO-E based), 15-min resolution;
we aggregate to daily mean load in GW.
"""
from __future__ import annotations

import datetime as dt
import time

import numpy as np
import pandas as pd
import requests

from ...config import HTTP_HEADERS

API = "https://api.energy-charts.info/public_power"
START_YEAR = 2018


def _quarters(start_year: int):
    today = dt.date.today()
    for year in range(start_year, today.year + 1):
        for q in range(4):
            s = dt.date(year, 3 * q + 1, 1)
            if s > today:
                return
            e = (dt.date(year + (q == 3), (3 * q + 3) % 12 + 1, 1) - dt.timedelta(days=1))
            yield s, min(e, today)


def _get_quarter(country: str, s: dt.date, e: dt.date, attempts: int = 6) -> dict | None:
    """GET one quarter with exponential back-off (the public API rate-limits bursts)."""
    for i in range(attempts):
        try:
            resp = requests.get(API, params={"country": country, "start": s.isoformat(), "end": e.isoformat()},
                                headers=HTTP_HEADERS, timeout=120)
            if resp.status_code == 200:
                time.sleep(0.5)
                return resp.json()
        except requests.RequestException:
            pass
        time.sleep(2 ** (i + 1))
    raise RuntimeError(f"Energy-Charts: could not fetch {country} {s}..{e} after {attempts} attempts")


def fetch_load(country: str = "de") -> pd.DataFrame:
    frames = []
    for s, e in _quarters(START_YEAR):
        data = _get_quarter(country, s, e)
        if data is None:
            continue
        load = next((p["data"] for p in data.get("production_types", []) if p["name"] == "Load"), None)
        if load is None:
            continue
        frames.append(pd.DataFrame({"ts": pd.to_datetime(data["unix_seconds"], unit="s", utc=True),
                                    "load_mw": pd.to_numeric(pd.Series(load), errors="coerce")}))
    if not frames:
        raise RuntimeError(f"Energy-Charts returned no load data for {country}")
    df = pd.concat(frames).dropna().drop_duplicates("ts")
    df["date"] = df["ts"].dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    counts = df.groupby("date")["load_mw"].count()
    daily = df.groupby("date")["load_mw"].mean() / 1000.0
    # Keep only days with (nearly) complete coverage so partial days do not bias the mean.
    full = counts[counts >= 0.9 * counts.median()].index
    out = daily.loc[daily.index.isin(full)].rename("load_gw").reset_index()
    out = out[out["load_gw"] > 0]
    out["load_gw"] = out["load_gw"].astype(float).round(4)
    return out.sort_values("date").reset_index(drop=True)


def fetch_load_with_weather(country: str, lat: float, lon: float) -> pd.DataFrame:
    from .open_meteo import fetch_daily_weather

    load = fetch_load(country)
    weather = fetch_daily_weather(lat, lon, load["date"].min().date(), load["date"].max().date())
    df = load.merge(weather, on="date", how="left")
    df[["temp_mean", "temp_max", "temp_min"]] = df[["temp_mean", "temp_max", "temp_min"]].interpolate(limit=3)
    df["heating_degree"] = np.clip(18.0 - df["temp_mean"], 0, None)
    df["cooling_degree"] = np.clip(df["temp_mean"] - 22.0, 0, None)
    return df.dropna().reset_index(drop=True)
