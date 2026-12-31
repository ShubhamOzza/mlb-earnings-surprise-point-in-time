"""Point-in-time features for each earnings report, and the reaction window used by the strategy."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .config import ROOT

RATIOS = ["pe_ratio", "forward_pe", "gross_margin", "roe", "debt_to_equity", "revenue_growth", "earnings_growth",
          "beta", "profit_margin", "current_ratio"]


def sha256(path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def load_earnings(cfg: dict) -> pd.DataFrame:
    if sha256(cfg["data"]["earnings"]) != cfg["data"]["sha256"]:
        raise ValueError("earnings file is not the registered one")
    e = pd.read_csv(ROOT / cfg["data"]["earnings"])
    ts = pd.to_datetime(e["earnings_date"]).dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    e["ts_ny"] = ts
    mins = ts.dt.hour * 60 + ts.dt.minute
    e["timing"] = np.select([mins < 9 * 60 + 30, mins >= 16 * 60], ["before_open", "after_close"], "during")
    e["date_ny"] = ts.dt.tz_localize(None).dt.normalize()
    return e.sort_values(["ticker", "date_ny"], kind="mergesort").reset_index(drop=True)


def safe_ratio(num, den):
    out = num / den.abs()
    return out.replace([np.inf, -np.inf], np.nan)


def history_features(e: pd.DataFrame) -> pd.DataFrame:
    g = e.groupby("ticker")
    surprise = safe_ratio(e["actual_eps"] - e["estimated_eps"], e["estimated_eps"]) * 100
    f = pd.DataFrame(index=e.index)
    for k in (1, 2, 3, 4):
        f[f"surprise_lag{k}"] = surprise.groupby(e["ticker"]).shift(k)
    lags = f[[f"surprise_lag{k}" for k in (1, 2, 3, 4)]]
    f["surprise_mean_4"] = lags.mean(axis=1)
    beat_lags = pd.concat([g["Y_beat_estimate"].shift(k) for k in (1, 2, 3, 4)], axis=1)
    f["beat_count_4"] = beat_lags.sum(axis=1, min_count=1)
    f["estimated_eps"] = e["estimated_eps"]
    f["estimate_vs_last_actual"] = safe_ratio(e["estimated_eps"] - g["actual_eps"].shift(1), g["actual_eps"].shift(1))
    f["estimate_vs_year_ago_actual"] = safe_ratio(e["estimated_eps"] - g["actual_eps"].shift(4), g["actual_eps"].shift(4))
    return f


def window_index(dates: pd.DatetimeIndex, day: pd.Timestamp, timing: str) -> tuple[int, int]:
    """Positions of the last close before the news and the first close after it."""
    if timing == "after_close":
        t0 = dates.searchsorted(day, "right") - 1
        return t0, t0 + 1
    t1 = dates.searchsorted(day, "left")
    return t1 - 1, t1


def price_features(e: pd.DataFrame, px: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fc = cfg["features"]["point_in_time"]
    dates = px.index
    rets = px.pct_change(fill_method=None)
    rows = []
    for i, r in e.iterrows():
        out = {"t0": pd.NaT, "t1": pd.NaT, "window_return": np.nan, "window_return_spy": np.nan}
        for n in fc["returns"]:
            out[f"return_{n}"] = np.nan
        out[f"volatility_{fc['volatility']}"] = np.nan
        out["excess_return_63"] = np.nan
        col = r["ticker"]
        if col in px.columns and dates[0] <= r["date_ny"] <= dates[-1]:
            t0, t1 = window_index(dates, r["date_ny"], r["timing"])
            if 63 <= t0 and t1 < len(dates):
                s, spy = px[col], px["SPY"]
                out["t0"], out["t1"] = dates[t0], dates[t1]
                out["window_return"] = s.iloc[t1] / s.iloc[t0] - 1
                out["window_return_spy"] = spy.iloc[t1] / spy.iloc[t0] - 1
                for n in fc["returns"]:
                    out[f"return_{n}"] = s.iloc[t0] / s.iloc[t0 - n] - 1
                v = fc["volatility"]
                out[f"volatility_{v}"] = rets[col].iloc[t0 - v + 1: t0 + 1].std()
                out["excess_return_63"] = out["return_63"] - (spy.iloc[t0] / spy.iloc[t0 - 63] - 1)
        rows.append(out)
    return pd.DataFrame(rows, index=e.index)


def build(cfg: dict, px: pd.DataFrame) -> pd.DataFrame:
    e = load_earnings(cfg)
    h = history_features(e)
    p = price_features(e, px, cfg)
    sec = pd.get_dummies(e["sector"].fillna("Unknown"), prefix="sector", dtype=float)
    df = pd.concat([e, h.add_prefix(""), p, sec], axis=1)
    df = df.loc[:, ~df.columns.duplicated()]
    df["quarter"] = df["date_ny"].dt.to_period("Q").astype(str)
    df["split"] = np.where(df["date_ny"] < pd.Timestamp(cfg["split"]["test_start"]), "train", "test")
    return df


def pit_columns(df: pd.DataFrame) -> list[str]:
    base = ["surprise_lag1", "surprise_lag2", "surprise_lag3", "surprise_lag4", "surprise_mean_4", "beat_count_4",
            "estimated_eps", "estimate_vs_last_actual", "estimate_vs_year_ago_actual", "return_21", "return_63",
            "volatility_63", "excess_return_63"]
    return base + sorted(c for c in df.columns if c.startswith("sector_"))
