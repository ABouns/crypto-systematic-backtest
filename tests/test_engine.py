import numpy as np
import pandas as pd
import pytest

from backtest.engine import run_backtest
from backtest.metrics import deflated_sharpe, max_drawdown, probabilistic_sharpe
from backtest.strategies import month_end_rebalance, time_series_momentum


@pytest.fixture
def prices():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2015-01-01", periods=800)
    rets = rng.normal(0.0003, 0.01, size=(len(idx), 3))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=list("ABC"))


def test_positions_are_lagged_one_day(prices):
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    w.iloc[10, 0] = 1.0
    res = run_backtest(prices, w, cost_bps=0)
    assert res.positions.iloc[10, 0] == 0.0
    assert res.positions.iloc[11, 0] == 1.0
    expected = prices["A"].iloc[11] / prices["A"].iloc[10] - 1
    assert res.returns.iloc[11] == pytest.approx(expected)


def test_no_lookahead_in_signal(prices):
    """Changing future prices must not change today's weights."""
    t = 500
    w_original = time_series_momentum(prices)
    shocked = prices.copy()
    shocked.iloc[t + 1:] *= 3.0
    w_shocked = time_series_momentum(shocked)
    pd.testing.assert_frame_equal(w_original.iloc[: t + 1], w_shocked.iloc[: t + 1])


def test_costs_reduce_returns_by_turnover(prices):
    w = time_series_momentum(prices)
    free = run_backtest(prices, w, cost_bps=0)
    costly = run_backtest(prices, w, cost_bps=10)
    diff = free.returns - costly.returns
    np.testing.assert_allclose(diff, free.turnover * 10 / 1e4)


def test_month_end_rebalance_is_constant_within_month(prices):
    w = month_end_rebalance(prices.pct_change().fillna(0))
    held = w.iloc[25:]  # after the first month end
    by_month = held.groupby(held.index.to_period("M"))
    # within a month only the last day (the rebalance) may differ from the rest
    for _, g in by_month:
        assert (g.iloc[:-1].nunique() <= 1).all()


def test_max_drawdown_simple_case():
    r = pd.Series([0.10, -0.50, 0.20])
    assert max_drawdown(r) == pytest.approx(-0.5)


def test_deflated_sharpe_is_below_psr(prices):
    r = prices["A"].pct_change().dropna()
    trials = np.random.default_rng(0).normal(0, 0.02, size=50)
    assert deflated_sharpe(r, trials) < probabilistic_sharpe(r, 0.0)


def test_funding_long_pays_short_receives(prices):
    funding = pd.DataFrame(0.001, index=prices.index, columns=prices.columns)
    long_a = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    long_a["A"] = 1.0
    res_long = run_backtest(prices, long_a, cost_bps=0, funding_rates=funding)
    res_short = run_backtest(prices, -long_a, cost_bps=0, funding_rates=funding)
    assert res_long.funding.iloc[5] == pytest.approx(-0.001)
    assert res_short.funding.iloc[5] == pytest.approx(0.001)


def test_funding_carry_is_dollar_neutral_and_shorts_high_funding():
    from backtest.strategies import funding_carry

    idx = pd.date_range("2023-01-01", periods=200, freq="8h", tz="UTC")
    cols = list("ABCDEF")
    prices = pd.DataFrame(100.0, index=idx, columns=cols)
    levels = np.array([5, 4, 3, 2, 1, 0]) * 1e-4      # A has highest funding, F lowest
    funding = pd.DataFrame(np.tile(levels, (len(idx), 1)), index=idx, columns=cols)
    w = funding_carry(funding, prices, window_days=3, n_side=2)
    last = w.iloc[-1]
    assert last.sum() == pytest.approx(0.0)
    assert last.abs().sum() == pytest.approx(1.0)
    assert (last[["A", "B"]] < 0).all() and (last[["E", "F"]] > 0).all()


def test_crypto_tsmom_no_lookahead():
    from backtest.strategies import crypto_tsmom

    rng = np.random.default_rng(2)
    idx = pd.date_range("2022-01-01", periods=900, freq="8h", tz="UTC")
    p = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (900, 4)), axis=0),
                     index=idx, columns=list("WXYZ"))
    t = 600
    shocked = p.copy()
    shocked.iloc[t + 1:] *= 0.2
    pd.testing.assert_frame_equal(crypto_tsmom(p).iloc[: t + 1], crypto_tsmom(shocked).iloc[: t + 1])
