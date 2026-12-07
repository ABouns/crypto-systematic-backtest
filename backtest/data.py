"""Price download with a local CSV cache so results are reproducible offline."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_prices(tickers, start="2007-01-01", end=None, refresh=False):
    """Return a DataFrame of dividend/split-adjusted daily closes (one column per ticker)."""
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"prices_{'_'.join(sorted(tickers))}.csv"

    if cache.exists() and not refresh:
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        raw = yf.download(tickers, start="2000-01-01", auto_adjust=True, progress=False)
        prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        prices.to_csv(cache)

    prices = prices[list(tickers)].loc[start:end]
    # Keep only dates where every asset trades, so no strategy gets a head start.
    return prices.dropna(how="any")
