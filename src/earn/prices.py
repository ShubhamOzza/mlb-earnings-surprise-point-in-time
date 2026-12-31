"""Download and cache daily adjusted closes for the earnings tickers and SPY (yfinance)."""
from __future__ import annotations

import pandas as pd

from .config import ROOT


def download(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)["Close"]
    return px.sort_index()


def load_or_download(cfg: dict) -> pd.DataFrame:
    out = ROOT / "data" / "prices.csv"
    if out.exists():
        return pd.read_csv(out, index_col=0, parse_dates=True)
    e = pd.read_csv(ROOT / cfg["data"]["earnings"])
    tickers = sorted(e["ticker"].unique()) + ["SPY"]
    px = download(tickers, "2019-06-01", "2026-06-30")
    px.to_csv(out)
    return px
