"""Dataset catalog: every dataset the pipeline knows about, all real-world data.

Each entry describes where the data comes from, which column is the regression target,
and (for temporal data) how to frame the forecasting problem.
Fetched data are cached as parquet in data/raw/ together with a small JSON sidecar.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Callable

import pandas as pd

from ..config import RAW_DIR, UPLOAD_DIR


@dataclass
class DatasetSpec:
    id: str
    name: str
    domain: str
    source: str
    url: str
    citation: str
    target: str
    task_type: str                      # "tabular" | "timeseries"
    loader: Callable[[], pd.DataFrame] = field(repr=False, compare=False)
    description: str = ""
    time_col: str | None = None
    freq: str | None = None             # "W" | "D" | "h"
    horizon: int = 1                    # steps ahead to forecast
    window: int = 0                     # max look-back steps for LSTM / lag features
    exog: list[str] = field(default_factory=list)
    featured: bool = True               # shown first in the UI; False = meta-knowledge-base only
    live: bool = False                  # source is updated continuously (refreshable)
    group: str = ""

    def public(self) -> dict:
        d = asdict(self)
        d.pop("loader", None)
        d.update(cache_info(self.id))
        return d


# --------------------------------------------------------------------------- loaders
def _ilinet(region: str) -> pd.DataFrame:
    from .sources.delphi import fetch_fluview

    df = fetch_fluview(region)
    return df[["week_start", "wili"]].dropna().reset_index(drop=True)


def _yahoo(ticker: str) -> pd.DataFrame:
    from .sources.yahoo import fetch_ticker

    return fetch_ticker(ticker)


def _grid(country: str, lat: float, lon: float) -> pd.DataFrame:
    from .sources.energy_charts import fetch_load_with_weather

    return fetch_load_with_weather(country, lat, lon)


def _diabetes() -> pd.DataFrame:
    from sklearn.datasets import load_diabetes

    data = load_diabetes(as_frame=True, scaled=False)
    df = data.frame.rename(columns={"target": "disease_progression"})
    df["sex"] = df["sex"].map({1.0: "female", 2.0: "male"}).fillna(df["sex"].astype(str))
    return df


def _energy_efficiency() -> pd.DataFrame:
    from .sources.uci import fetch_energy_efficiency

    return fetch_energy_efficiency()


def _appliances() -> pd.DataFrame:
    from .sources.uci import fetch_appliances

    return fetch_appliances()


def _openml(data_id: int, target: str | None = None) -> pd.DataFrame:
    from .sources.openml_src import fetch_openml

    df, tgt, name = fetch_openml(data_id, target)
    _write_sidecar_extra(f"openml_{data_id}" if target is None else None, {"target": tgt, "name": name})
    return df


# --------------------------------------------------------------------------- catalog
_ILI_CITE = ("CDC ILINet via Delphi Epidata API — Farrow et al., Carnegie Mellon Delphi Group; "
             "https://cmu-delphi.github.io/delphi-epidata/")
_YF_CITE = "Yahoo Finance daily prices (via yfinance)"
_EC_CITE = ("Fraunhofer ISE Energy-Charts (public_power, ENTSO-E based) + Open-Meteo ERA5 weather "
            "(Zippenfeld, 2023; Hersbach et al., 2020)")


def _builtin_specs() -> list[DatasetSpec]:
    specs: list[DatasetSpec] = [
        DatasetSpec(
            id="ilinet_nat", name="US Influenza-Like Illness (CDC ILINet, national)", domain="Healthcare",
            source="Delphi Epidata API", url="https://api.delphi.cmu.edu/epidata/fluview/",
            citation=_ILI_CITE, target="wili", task_type="timeseries", loader=partial(_ilinet, "nat"),
            description="Weekly % of outpatient visits for influenza-like illness (weighted ILI), "
                        "2002-present. Forecast next week's healthcare demand signal.",
            time_col="week_start", freq="W", horizon=1, window=26, live=True, group="healthcare"),
        DatasetSpec(
            id="diabetes", name="Diabetes Disease Progression (Efron et al., 2004)", domain="Healthcare",
            source="scikit-learn bundled dataset", url="https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html",
            citation="Efron, Hastie, Johnstone & Tibshirani (2004), Least Angle Regression, Annals of Statistics",
            target="disease_progression", task_type="tabular", loader=_diabetes,
            description="442 patients: age, sex, BMI, blood pressure and six serum measurements; "
                        "target is disease progression one year after baseline.", group="healthcare"),
        DatasetSpec(
            id="sp500_vol", name="S&P 500 Realised Volatility (financial risk)", domain="Finance",
            source="Yahoo Finance", url="https://finance.yahoo.com/quote/%5EGSPC", citation=_YF_CITE,
            target="rv5", task_type="timeseries", loader=partial(_yahoo, "^GSPC"),
            description="Daily S&P 500 index since 2005. Target: annualised 5-day realised volatility (%), "
                        "forecast 5 trading days ahead.",
            time_col="date", freq="D", horizon=5, window=30,
            exog=["abs_return", "hl_range", "log_volume_change", "rv22"], live=True, group="finance"),
        DatasetSpec(
            id="nifty_vol", name="NIFTY 50 Realised Volatility (financial risk)", domain="Finance",
            source="Yahoo Finance", url="https://finance.yahoo.com/quote/%5ENSEI", citation=_YF_CITE,
            target="rv5", task_type="timeseries", loader=partial(_yahoo, "^NSEI"),
            description="Daily NIFTY 50 index (NSE India). Target: annualised 5-day realised volatility (%), "
                        "forecast 5 trading days ahead.",
            time_col="date", freq="D", horizon=5, window=30,
            exog=["abs_return", "hl_range", "log_volume_change", "rv22"], live=True, group="finance"),
        DatasetSpec(
            id="grid_load_de", name="Germany Daily Electricity Load + Weather (smart grid)", domain="Energy",
            source="Energy-Charts API + Open-Meteo", url="https://api.energy-charts.info/", citation=_EC_CITE,
            target="load_gw", task_type="timeseries", loader=partial(_grid, "de", 50.11, 8.68),
            description="Daily mean national grid load (GW) since 2018 joined with daily temperature "
                        "(Frankfurt). Forecast next day's load.",
            time_col="date", freq="D", horizon=1, window=28,
            exog=["temp_mean", "temp_max", "temp_min", "heating_degree", "cooling_degree"], live=True,
            group="energy"),
        DatasetSpec(
            id="appliances_energy", name="Appliances Energy Use, Low-Energy House (UCI)", domain="Energy",
            source="UCI ML Repository #374", url="https://archive.ics.uci.edu/dataset/374",
            citation="Candanedo, Feldheim & Deramaix (2017), Energy and Buildings 140:81-97",
            target="appliances_wh", task_type="timeseries", loader=_appliances,
            description="4.5 months of sensor data from a house in Belgium, aggregated hourly. "
                        "Forecast next hour's appliance energy (Wh).",
            time_col="timestamp", freq="h", horizon=1, window=24,
            exog=["lights", "T1", "RH_1", "T2", "RH_2", "T_out", "RH_out", "Windspeed"], group="energy"),
        DatasetSpec(
            id="energy_efficiency", name="Building Energy Efficiency — Heating Load (UCI)", domain="Energy",
            source="UCI ML Repository #242", url="https://archive.ics.uci.edu/dataset/242",
            citation="Tsanas & Xifara (2012), Energy and Buildings 49:560-567",
            target="heating_load", task_type="tabular", loader=_energy_efficiency,
            description="768 building designs described by 8 geometric parameters; predict heating load.",
            group="energy"),
        DatasetSpec(
            id="ames_housing", name="Ames House Prices (resource valuation)", domain="Real estate / resource allocation",
            source="OpenML #42165", url="https://www.openml.org/d/42165",
            citation="De Cock (2011), Journal of Statistics Education 19(3)",
            target="SalePrice", task_type="tabular", loader=partial(_openml, 42165, "SalePrice"),
            description="1,460 residential sales in Ames, Iowa with 79 mostly categorical attributes.",
            group="real_estate"),
    ]
    # Additional real datasets used to grow the meta-knowledge base (Fig. 3).
    for r in range(1, 11):
        specs.append(DatasetSpec(
            id=f"ilinet_hhs{r}", name=f"CDC ILINet — HHS Region {r}", domain="Healthcare",
            source="Delphi Epidata API", url="https://api.delphi.cmu.edu/epidata/fluview/", citation=_ILI_CITE,
            target="wili", task_type="timeseries", loader=partial(_ilinet, f"hhs{r}"),
            time_col="week_start", freq="W", horizon=1, window=26, featured=False, live=True, group="healthcare"))
    for sid, ticker, label in [("dji_vol", "^DJI", "Dow Jones"), ("nasdaq_vol", "^IXIC", "NASDAQ Composite"),
                               ("ftse_vol", "^FTSE", "FTSE 100"), ("n225_vol", "^N225", "Nikkei 225"),
                               ("jpm_vol", "JPM", "JPMorgan Chase"), ("hdfcbank_vol", "HDFCBANK.NS", "HDFC Bank")]:
        specs.append(DatasetSpec(
            id=sid, name=f"{label} Realised Volatility", domain="Finance", source="Yahoo Finance",
            url=f"https://finance.yahoo.com/quote/{ticker}", citation=_YF_CITE, target="rv5",
            task_type="timeseries", loader=partial(_yahoo, ticker), time_col="date", freq="D", horizon=5,
            window=30, exog=["abs_return", "hl_range", "log_volume_change", "rv22"], featured=False, live=True,
            group="finance"))
    for cc, lat, lon, city in [("fr", 48.85, 2.35, "Paris"), ("nl", 52.37, 4.90, "Amsterdam"),
                               ("at", 48.21, 16.37, "Vienna")]:
        specs.append(DatasetSpec(
            id=f"grid_load_{cc}", name=f"{cc.upper()} Daily Electricity Load + Weather ({city})", domain="Energy",
            source="Energy-Charts API + Open-Meteo", url="https://api.energy-charts.info/", citation=_EC_CITE,
            target="load_gw", task_type="timeseries", loader=partial(_grid, cc, lat, lon), time_col="date",
            freq="D", horizon=1, window=28,
            exog=["temp_mean", "temp_max", "temp_min", "heating_degree", "cooling_degree"],
            featured=False, live=True, group="energy"))
    return specs


def _ctr23_specs() -> list[DatasetSpec]:
    """OpenML-CTR23 suite members; ids are listed in a sidecar once fetched (see build_kb)."""
    ids_file = RAW_DIR / "ctr23_ids.json"
    if not ids_file.exists():
        return []
    specs = []
    for did in json.loads(ids_file.read_text()):
        sid = f"openml_{did}"
        extra = _read_sidecar(sid)
        specs.append(DatasetSpec(
            id=sid, name=extra.get("name", f"OpenML dataset {did}"), domain="Benchmark (OpenML-CTR23)",
            source=f"OpenML #{did}", url=f"https://www.openml.org/d/{did}",
            citation="Fischer, Feurer & Bischl (2023), OpenML-CTR23 — a curated tabular regression benchmarking suite",
            target=extra.get("target", ""), task_type="tabular", loader=partial(_openml, did),
            featured=False, group="benchmark"))
    return specs


def _upload_specs() -> list[DatasetSpec]:
    specs = []
    for meta_file in sorted(UPLOAD_DIR.glob("*.json")):
        meta = json.loads(meta_file.read_text())
        csv_path = UPLOAD_DIR / meta["file"]
        specs.append(DatasetSpec(
            id=meta["id"], name=meta["name"], domain=meta.get("domain", "User upload"), source="CSV upload",
            url="", citation=meta.get("citation", "User-provided data"), target=meta["target"],
            task_type="timeseries" if meta.get("time_col") else "tabular",
            loader=partial(pd.read_csv, csv_path), time_col=meta.get("time_col") or None,
            freq=meta.get("freq"), horizon=int(meta.get("horizon", 1)), window=int(meta.get("window", 24)),
            exog=meta.get("exog", []), description=meta.get("description", ""), group="upload"))
    return specs


def all_specs(include_kb_only: bool = True) -> list[DatasetSpec]:
    specs = _builtin_specs() + _upload_specs() + _ctr23_specs()
    return specs if include_kb_only else [s for s in specs if s.featured]


def get_spec(dataset_id: str) -> DatasetSpec:
    for s in all_specs():
        if s.id == dataset_id:
            return s
    if dataset_id.startswith("openml_"):
        did = int(dataset_id.split("_", 1)[1])
        extra = _read_sidecar(dataset_id)
        return DatasetSpec(id=dataset_id, name=extra.get("name", dataset_id), domain="Benchmark (OpenML)",
                           source=f"OpenML #{did}", url=f"https://www.openml.org/d/{did}", citation="OpenML",
                           target=extra.get("target", ""), task_type="tabular", loader=partial(_openml, did),
                           featured=False, group="benchmark")
    raise KeyError(f"Unknown dataset '{dataset_id}'")


# --------------------------------------------------------------------------- cache
def _paths(dataset_id: str):
    return RAW_DIR / f"{dataset_id}.parquet", RAW_DIR / f"{dataset_id}.json"


def _read_sidecar(dataset_id: str) -> dict:
    _, js = _paths(dataset_id)
    return json.loads(js.read_text()) if js.exists() else {}


_pending_extra: dict[str, dict] = {}


def _write_sidecar_extra(dataset_id: str | None, extra: dict) -> None:
    if dataset_id:
        _pending_extra[dataset_id] = extra


def cache_info(dataset_id: str) -> dict:
    side = _read_sidecar(dataset_id)
    return {"cached": _paths(dataset_id)[0].exists(), "fetched_at": side.get("fetched_at"),
            "n_rows": side.get("n_rows"), "n_cols": side.get("n_cols")}


def _sanitize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    for c in df.columns:
        col = df[c]
        if not (pd.api.types.is_numeric_dtype(col) or pd.api.types.is_datetime64_any_dtype(col)
                or isinstance(col.dtype, pd.CategoricalDtype)):
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().sum() >= 0.95 * df[c].notna().sum() and df[c].notna().any():
                df[c] = converted
            else:
                df[c] = df[c].astype("string")
    return df


def load_dataset(dataset_id: str, refresh: bool = False) -> tuple[pd.DataFrame, DatasetSpec]:
    spec = get_spec(dataset_id)
    pq, js = _paths(dataset_id)
    if spec.group == "upload":
        return _sanitize(spec.loader()), spec
    if pq.exists() and not refresh:
        df = pd.read_parquet(pq)
    else:
        df = _sanitize(spec.loader())
        if df.empty:
            raise RuntimeError(f"Dataset {dataset_id} is empty")
        df.to_parquet(pq, index=False)
        side = _read_sidecar(dataset_id)
        side.update(_pending_extra.pop(dataset_id, {}))
        side.update({"fetched_at": dt.datetime.now().isoformat(timespec="seconds"),
                     "n_rows": int(len(df)), "n_cols": int(df.shape[1]), "source": spec.source})
        js.write_text(json.dumps(side, indent=2))
        if not spec.target:  # OpenML suite datasets learn their target on first fetch
            spec = get_spec(dataset_id)
    if spec.time_col and spec.time_col in df.columns:
        df[spec.time_col] = pd.to_datetime(df[spec.time_col])
        df = df.sort_values(spec.time_col).reset_index(drop=True)
    return df, spec
