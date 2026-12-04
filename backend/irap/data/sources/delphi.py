"""CDC ILINet (influenza-like illness) surveillance via the Delphi Epidata API.

Source: https://cmu-delphi.github.io/delphi-epidata/api/fluview.html
Data are real weekly outpatient ILI reports collected by the US CDC; no API key needed.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import requests

from ...config import HTTP_HEADERS

API = "https://api.delphi.cmu.edu/epidata/fluview/"
# Year-round ILINet reporting begins with the 2002-03 season (week 40 of 2002).
START_EPIWEEK = 200240


def epiweek_to_date(epiweek: int) -> dt.date:
    """Return the Sunday that starts the given MMWR/CDC epiweek (YYYYWW)."""
    year, week = divmod(int(epiweek), 100)
    jan4 = dt.date(year, 1, 4)
    # MMWR weeks start on Sunday; week 1 contains Jan 4.
    week1_start = jan4 - dt.timedelta(days=(jan4.weekday() + 1) % 7)
    return week1_start + dt.timedelta(weeks=week - 1)


def _current_epiweek() -> int:
    today = dt.date.today()
    for year in (today.year + 1, today.year, today.year - 1):
        for week in range(53, 0, -1):
            try:
                start = epiweek_to_date(year * 100 + week)
            except ValueError:
                continue
            if start <= today:
                return year * 100 + week
    raise RuntimeError("could not determine current epiweek")


def fetch_fluview(region: str = "nat") -> pd.DataFrame:
    params = {"regions": region, "epiweeks": f"{START_EPIWEEK}-{_current_epiweek()}"}
    resp = requests.get(API, params=params, headers=HTTP_HEADERS, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("result") != 1 or not payload.get("epidata"):
        raise RuntimeError(f"Delphi fluview returned no data for {region}: {payload.get('message')}")
    df = pd.DataFrame(payload["epidata"])
    df["week_start"] = pd.to_datetime(df["epiweek"].map(epiweek_to_date))
    keep = ["week_start", "epiweek", "wili", "ili", "num_ili", "num_patients", "num_providers"]
    df = df[keep].sort_values("week_start").drop_duplicates("week_start").reset_index(drop=True)
    for col in ("wili", "ili", "num_ili", "num_patients", "num_providers"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
