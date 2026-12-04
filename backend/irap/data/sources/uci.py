"""Datasets from the UCI Machine Learning Repository (downloaded from archive.ics.uci.edu)."""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import requests

from ...config import HTTP_HEADERS

ENERGY_EFFICIENCY_URL = "https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip"
APPLIANCES_URL = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"


def _zip(url: str) -> zipfile.ZipFile:
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=180)
    resp.raise_for_status()
    return zipfile.ZipFile(io.BytesIO(resp.content))


def fetch_energy_efficiency() -> pd.DataFrame:
    """Tsanas & Xifara (2012): 768 simulated building shapes, heating/cooling load."""
    zf = _zip(ENERGY_EFFICIENCY_URL)
    name = next(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
    df = pd.read_excel(zf.open(name))
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = ["relative_compactness", "surface_area", "wall_area", "roof_area", "overall_height",
                  "orientation", "glazing_area", "glazing_area_distribution", "heating_load", "cooling_load"]
    return df.drop(columns=["cooling_load"])


def fetch_appliances() -> pd.DataFrame:
    """Candanedo et al. (2017): low-energy house in Belgium, 10-min logging; aggregated hourly."""
    zf = _zip(APPLIANCES_URL)
    name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
    df = pd.read_csv(zf.open(name), parse_dates=["date"])
    df = df.drop(columns=[c for c in ("rv1", "rv2") if c in df.columns])  # random noise columns
    hourly = df.set_index("date").resample("1h").mean()
    hourly["Appliances"] = df.set_index("date")["Appliances"].resample("1h").sum()  # Wh per hour
    keep = ["Appliances", "lights", "T1", "RH_1", "T2", "RH_2", "T_out", "RH_out", "Windspeed",
            "Press_mm_hg", "Visibility", "Tdewpoint"]
    hourly = hourly[keep].dropna().reset_index().rename(columns={"date": "timestamp",
                                                                 "Appliances": "appliances_wh"})
    return hourly
