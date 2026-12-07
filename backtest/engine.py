"""Vectorised backtest engine for daily or intraday bars."""
from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series        # net portfolio return per bar
    gross_returns: pd.Series  # price PnL only
    funding: pd.Series        # funding PnL per bar (0 for unlevered spot/ETFs)
    costs: pd.Series          # trading costs per bar
    positions: pd.DataFrame   # weights actually held over each bar
    turnover: pd.Series       # sum of |weight changes| per bar

    @property
    def equity(self):
        return (1 + self.returns).cumprod()


def run_backtest(prices, target_weights, cost_bps=5.0, funding_rates=None):
    """Simulate holding `target_weights` with a one-bar execution lag.

    Weights decided at the close of bar t are held over bar t+1, so the
    return of bar t+1 is never used to choose the position that earns it
    (no look-ahead). Costs are `cost_bps` basis points per unit of turnover.

    `funding_rates` (same shape as prices, perpetual futures only) is the
    rate settled at the end of each bar. Longs pay it and shorts receive it,
    so the funding PnL is -position * rate.
    """
    target_weights = target_weights.reindex(prices.index).fillna(0.0)
    asset_returns = prices.pct_change().fillna(0.0)

    positions = target_weights.shift(1).fillna(0.0)
    turnover = positions.diff().abs().sum(axis=1)
    turnover.iloc[0] = positions.iloc[0].abs().sum()

    gross = (positions * asset_returns).sum(axis=1)
    if funding_rates is not None:
        f = funding_rates.reindex(index=prices.index, columns=prices.columns).fillna(0.0)
        funding = -(positions * f).sum(axis=1)
    else:
        funding = pd.Series(0.0, index=prices.index)
    costs = turnover * cost_bps / 1e4
    net = gross + funding - costs
    return BacktestResult(net, gross, funding, costs, positions, turnover)
