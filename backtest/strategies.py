"""Signal functions. Each takes a price DataFrame and returns target weights.

Weights returned for date t only use information available at the close of t.
The engine is responsible for lagging them by one day before applying them.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def month_end_rebalance(weights):
    """Hold month-end weights constant until the next month end."""
    month_ends = weights.groupby(weights.index.to_period("M")).tail(1).index
    is_month_end = pd.Series(weights.index.isin(month_ends), index=weights.index)
    out = weights.where(is_month_end, axis=0)
    return out.ffill().fillna(0.0)


def equal_weight(prices):
    """Benchmark: equal weight in every asset, rebalanced monthly."""
    w = pd.DataFrame(1.0 / prices.shape[1], index=prices.index, columns=prices.columns)
    return month_end_rebalance(w)


def sma_crossover(prices, fast=50, slow=200):
    """Long an asset (equal weight) when its fast SMA is above its slow SMA, else flat."""
    signal = (prices.rolling(fast).mean() > prices.rolling(slow).mean()).astype(float)
    signal[prices.rolling(slow).mean().isna()] = 0.0
    return month_end_rebalance(signal / prices.shape[1])


def time_series_momentum(prices, lookback_months=12, vol_target=0.10, vol_window=60,
                         long_only=False, max_leverage=2.0):
    """Time-series momentum (Moskowitz, Ooi & Pedersen, 2012).

    Each asset gets sign(past `lookback_months` return), scaled so that its
    ex-ante volatility equals vol_target / n_assets. Gross leverage is capped.
    """
    lookback = int(lookback_months * 21)
    rets = prices.pct_change()

    past_return = prices / prices.shift(lookback) - 1
    direction = np.sign(past_return)
    if long_only:
        direction = direction.clip(lower=0)

    ann_vol = rets.rolling(vol_window).std() * np.sqrt(TRADING_DAYS)
    n = prices.shape[1]
    w = direction * (vol_target / n) / ann_vol
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    gross = w.abs().sum(axis=1)
    scale = (max_leverage / gross).clip(upper=1.0).fillna(1.0)
    w = w.mul(scale, axis=0)
    return month_end_rebalance(w)


# ---------------------------------------------------------------------------
# Crypto perpetual futures (8h bars, 3 per day)
# ---------------------------------------------------------------------------
BARS_PER_DAY = 3


def rebalance_every(weights, n_bars):
    """Only trade every `n_bars` bars; hold the last decided weights in between."""
    keep = pd.Series(np.arange(len(weights)) % n_bars == 0, index=weights.index)
    return weights.where(keep, axis=0).ffill().fillna(0.0)


def crypto_tsmom(prices, lookback_days=30, vol_target=0.20, vol_days=30,
                 long_only=False, max_leverage=2.0, rebalance_bars=BARS_PER_DAY):
    """Time-series momentum per coin, inverse-volatility sized, portfolio-level leverage cap."""
    lb, vw = lookback_days * BARS_PER_DAY, vol_days * BARS_PER_DAY
    past_return = prices / prices.shift(lb) - 1
    direction = np.sign(past_return)
    if long_only:
        direction = direction.clip(lower=0)

    ann_vol = prices.pct_change().rolling(vw).std() * np.sqrt(365 * BARS_PER_DAY)
    n_live = prices.notna().sum(axis=1).clip(lower=1)
    w = direction.mul(vol_target / n_live, axis=0) / ann_vol
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    gross = w.abs().sum(axis=1)
    w = w.mul((max_leverage / gross).clip(upper=1.0).fillna(1.0), axis=0)
    return rebalance_every(w, rebalance_bars)


def funding_carry(funding, prices, window_days=7, n_side=3, gross=1.0,
                  rebalance_bars=BARS_PER_DAY):
    """Cross-sectional funding carry, dollar-neutral.

    Short the `n_side` coins with the highest trailing average funding (longs
    there are paying a lot to stay in) and long the `n_side` with the lowest.
    The book earns the funding spread but carries price risk between the legs.
    """
    avg = funding.rolling(window_days * BARS_PER_DAY).mean()
    avg = avg.where(prices.notna())
    rank_hi = avg.rank(axis=1, ascending=False)
    rank_lo = avg.rank(axis=1, ascending=True)
    enough = avg.notna().sum(axis=1) >= 2 * n_side

    per_leg = gross / (2 * n_side)
    w = (rank_lo <= n_side).astype(float) * per_leg - (rank_hi <= n_side).astype(float) * per_leg
    w = w.where(enough, 0.0, axis=0).fillna(0.0)
    return rebalance_every(w, rebalance_bars)
