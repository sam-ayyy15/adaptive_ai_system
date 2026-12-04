"""Historical and recent daily weather from Open-Meteo (no key required).

Archive API (ERA5 reanalysis) for history plus the forecast API's `past_days`
for the last few days that the archive has not published yet.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import requests

from ...config import HTTP_HEADERS

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
DAILY = "temperature_2m_mean,temperature_2m_max,temperature_2m_min"


def _frame(payload: dict) -> pd.DataFrame:
    d = payload["daily"]
    return pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "temp_mean": pd.to_numeric(pd.Series(d["temperature_2m_mean"]), errors="coerce"),
        "temp_max": pd.to_numeric(pd.Series(d["temperature_2m_max"]), errors="coerce"),
        "temp_min": pd.to_numeric(pd.Series(d["temperature_2m_min"]), errors="coerce"),
    })


def fetch_daily_weather(lat: float, lon: float, start: dt.date, end: dt.date) -> pd.DataFrame:
    params = {"latitude": lat, "longitude": lon, "start_date": start.isoformat(),
              "end_date": end.isoformat(), "daily": DAILY, "timezone": "Europe/Berlin"}
    resp = requests.get(ARCHIVE, params=params, headers=HTTP_HEADERS, timeout=120)
    resp.raise_for_status()
    hist = _frame(resp.json())
    # Fill the most recent days (archive lags ~5 days) from the forecast endpoint.
    try:
        recent = requests.get(FORECAST, params={"latitude": lat, "longitude": lon, "daily": DAILY,
                                                "past_days": 30, "forecast_days": 1,
                                                "timezone": "Europe/Berlin"},
                              headers=HTTP_HEADERS, timeout=60)
        recent.raise_for_status()
        rec = _frame(recent.json())
        rec = rec[rec["date"] <= pd.Timestamp(end)]
        hist = pd.concat([hist.dropna(), rec.dropna()]).drop_duplicates("date", keep="first")
    except requests.RequestException:
        pass
    return hist.sort_values("date").reset_index(drop=True)
