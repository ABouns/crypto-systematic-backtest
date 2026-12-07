"""Binance USDT-margined perpetual futures data from the public REST API (no key needed).

Bars are 8 hours, so each bar closes exactly on a funding settlement
(00:00, 08:00, 16:00 UTC). Everything is cached to data/ as CSV.
"""
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://fapi.binance.com"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "binance"
BAR = "8h"


def _get(path, params):
    for attempt in range(5):
        r = requests.get(BASE + path, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 ** attempt)
    r.raise_for_status()


def _to_ms(ts):
    return int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000)


def download_klines(symbol, start, end):
    """Close prices of 8h bars, indexed by bar close time (UTC)."""
    rows, cursor, stop = [], _to_ms(start), _to_ms(end)
    while cursor < stop:
        batch = _get("/fapi/v1/klines", {"symbol": symbol, "interval": BAR,
                                         "startTime": cursor, "endTime": stop, "limit": 1500})
        if not batch:
            break
        rows += batch
        cursor = batch[-1][0] + 1
        time.sleep(0.1)
    df = pd.DataFrame(rows).iloc[:, [6, 4, 7]]
    df.columns = ["close_time", "close", "quote_volume"]
    # close_time is bar_open + 8h - 1ms; round up to the settlement timestamp
    df.index = pd.to_datetime(df.close_time + 1, unit="ms", utc=True)
    return df[["close", "quote_volume"]].astype(float)


def download_funding(symbol, start, end):
    """Realised funding rates, indexed by settlement time (UTC, rounded to the hour)."""
    rows, cursor, stop = [], _to_ms(start), _to_ms(end)
    while cursor < stop:
        batch = _get("/fapi/v1/fundingRate", {"symbol": symbol, "startTime": cursor,
                                              "endTime": stop, "limit": 1000})
        if not batch:
            break
        rows += batch
        cursor = batch[-1]["fundingTime"] + 1
        time.sleep(0.1)
    df = pd.DataFrame(rows)
    idx = pd.to_datetime(df.fundingTime, unit="ms", utc=True).dt.round("h")
    return pd.Series(df.fundingRate.astype(float).values, index=idx, name=symbol)


def load_perp_panel(symbols, start="2021-01-01", end=None, refresh=False):
    """Return (prices, funding, volume) DataFrames on a common 8h grid."""
    end = end or pd.Timestamp.utcnow().floor("D").strftime("%Y-%m-%d")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prices, funding, volume = {}, {}, {}
    for sym in symbols:
        k_path, f_path = DATA_DIR / f"{sym}_klines.csv", DATA_DIR / f"{sym}_funding.csv"
        if refresh or not k_path.exists():
            download_klines(sym, start, end).to_csv(k_path)
            download_funding(sym, start, end).to_csv(f_path)
        k = pd.read_csv(k_path, index_col=0, parse_dates=True)
        f = pd.read_csv(f_path, index_col=0, parse_dates=True).iloc[:, 0]
        prices[sym], volume[sym] = k["close"], k["quote_volume"]
        # Some symbols switched to 4h funding at times: sum settlements within each 8h bar
        funding[sym] = f.groupby(f.index.ceil(BAR)).sum()

    prices = pd.DataFrame(prices).sort_index().loc[start:end]
    grid = prices.index
    funding = pd.DataFrame(funding).reindex(grid).fillna(0.0)
    volume = pd.DataFrame(volume).reindex(grid)
    return prices, funding, volume
