"""Daily market data from Yahoo Finance (via the `yfinance` client).

Builds a financial-risk regression target: realised volatility, i.e. the annualised
standard deviation of daily log returns over the trailing 5 trading days. Forecasting
future volatility is a standard quantitative-risk task (volatility clustering).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START = "2005-01-01"


def fetch_ticker(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    hist = yf.Ticker(ticker).history(start=START, auto_adjust=True, actions=False)
    if hist is None or hist.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {ticker}")
    hist = hist.reset_index()
    hist["Date"] = pd.to_datetime(hist["Date"]).dt.tz_localize(None).dt.normalize()
    df = pd.DataFrame({
        "date": hist["Date"],
        "close": hist["Close"].astype(float),
        "high": hist["High"].astype(float),
        "low": hist["Low"].astype(float),
        "volume": hist["Volume"].astype(float),
    })
    df = df[df["close"] > 0].drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df["log_return"] = np.log(df["close"]).diff()
    df["abs_return"] = df["log_return"].abs()
    df["hl_range"] = np.log(df["high"] / df["low"]).replace([np.inf, -np.inf], np.nan)
    vol = df["volume"].replace(0, np.nan)
    df["log_volume_change"] = np.log(vol).diff()
    df["rv5"] = df["log_return"].rolling(5).std() * np.sqrt(252) * 100  # annualised %
    df["rv22"] = df["log_return"].rolling(22).std() * np.sqrt(252) * 100
    df = df.dropna(subset=["rv22"]).reset_index(drop=True)
    return df[["date", "close", "log_return", "abs_return", "hl_range", "log_volume_change", "rv22", "rv5"]]
