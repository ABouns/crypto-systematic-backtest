# Systematic strategies on crypto perpetuals: a walk-forward backtest

A small, transparent backtesting framework and a study of two systematic
strategies on Binance USDT-margined perpetual futures:

1. **Time-series momentum (trend):** trade each coin in the direction of its own
   past return, sized by inverse volatility.
2. **Funding-rate carry:** a dollar-neutral book that is short the perps paying
   the highest funding and long those paying the lowest, collecting the
   funding spread every 8 hours.

My goal was not to find a strategy that looks great on paper. It was to set up
an evaluation protocol that is hard to fool myself with: no look-ahead, funding
and trading costs in the PnL, a strict in-sample / out-of-sample split, and a
multiple-testing correction for the parameter search.

## Setup

| | |
|---|---|
| Universe | 14 liquid Binance USDT-M perps (BTC, ETH, BNB, XRP, ADA, SOL, DOGE, LTC, LINK, DOT, AVAX, TRX, BCH, ATOM) |
| Data | 8h bars aligned with funding settlements (00/08/16 UTC), realised funding history, public Binance REST API |
| In-sample | 2021-01-01 to 2023-12-31 (parameter search) |
| Out-of-sample | 2024-01-01 to 2026-12 (parameters frozen) |
| Execution | weights decided at bar close t are held over bar t+1; rebalanced daily |
| Costs | 5 bps per unit turnover (roughly taker fee + slippage), stress-tested from 0 to 20 bps |
| Funding | longs pay, shorts receive, booked every 8h on the position held |

## Method

**Search.** 22 configurations in total: 10 for momentum (lookback 7 to 90 days,
long/short or long-only) and 12 for carry (funding averaging window 1 to 14 days,
2 to 4 coins per leg). The best of each family on in-sample Sharpe is selected.

**Is the in-sample winner real?** Picking the best of 22 backtests inflates the
Sharpe ratio. I report:
- the **Probabilistic Sharpe Ratio** (Bailey & López de Prado, 2012),
  P(true SR > 0), with a standard error corrected for the skewness and fat tails
  of the returns;
- the **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014), which replaces
  the benchmark 0 by the Sharpe you would expect from the *best of 22 trials
  with no skill at all*.

**Out-of-sample uncertainty.** Sharpe ratio confidence intervals from a
moving-block bootstrap (21-day blocks), which keeps the volatility clustering
and autocorrelation that an iid bootstrap would destroy.

**Tests** (`pytest`) check the things that silently ruin backtests: positions
lag signals by one bar, perturbing future prices never changes past weights,
costs equal turnover × bps, longs pay and shorts receive funding, and the carry
book is dollar-neutral.

## Results

### In-sample selection (2021 to 2023, 22 trials)

| Selected | IS Sharpe | PSR (SR > 0) | Deflated Sharpe |
|---|---|---|---|
| TSMOM 7d long-only | 1.49 | 0.995 | 0.84 |
| Carry 3d, top/bottom 2 | 1.66 | 0.998 | 0.91 |

Both look convincing in-sample, even after deflation.

### Out-of-sample (2024 onwards, 5 bps costs, funding included)

| Strategy | CAGR | Vol | Sharpe [95% CI] | Max DD | Corr. BTC | Funding PnL/yr | Costs/yr |
|---|---|---|---|---|---|---|---|
| TSMOM 7d long-only | 4.0% | 10.1% | 0.44 [-0.80, 1.78] | -14.4% | 0.56 | -1.0% | -1.1% |
| Carry 3d top/bottom 2 | 3.8% | 24.7% | 0.27 [-1.04, 1.41] | -39.1% | -0.13 | +8.0% | -10.9% |
| 50/50 blend | 5.0% | 12.6% | 0.45 [-0.72, 1.59] | -18.2% | 0.09 | +3.5% | -5.9% |
| BTC perp buy & hold | -2.8% | 46.2% | 0.17 | -67.6% | 1.00 | -6.9% | 0.0% |
| Equal-weight long basket | -17.4% | 60.7% | -0.01 | -76.7% | 0.84 | -3.8% | 0.0% |

![Out-of-sample equity](results/crypto/equity_out_of_sample.png)

### Sensitivity to trading costs (out of sample)

| bps per turnover | 0 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| TSMOM Sharpe | 0.55 | 0.51 | 0.44 | 0.32 | 0.10 |
| Carry Sharpe | 0.72 | 0.54 | 0.27 | -0.17 | -1.05 |
| Blend Sharpe | 0.92 | 0.73 | 0.45 | -0.02 | -0.94 |

## What I take from this

- **In-sample Sharpe ratios of about 1.5 fell to roughly 0.3-0.45 out of sample.**
  A Deflated Sharpe of 0.84-0.91 was not enough protection. Part of this is
  regime change: 2021 had extreme, widely dispersed funding rates, and the
  spread has compressed since (see below). Three years of in-sample data is
  basically one crypto cycle.
- **Out-of-sample confidence intervals all include zero.** With roughly three
  years of data, I cannot statistically tell any of these strategies apart from
  each other or from zero. That matters for sizing.
- **The carry signal is real before costs, but execution decides whether it pays.**
  The carry book earns about 8%/yr in funding plus 9.6%/yr in price PnL, but it
  turns over about 218× a year. At 0 bps it has a 0.72 Sharpe and at 10 bps it
  loses money. This is the most interesting result to me. The edge belongs to
  whoever can trade it as a maker with low fees, or with smarter rebalancing
  (no-trade bands, signal smoothing). It does not belong to whoever has the best
  signal.
- **Diversification works.** Trend (correlation 0.56 with BTC) and carry (-0.13)
  are nearly uncorrelated, and the blend has the best risk-adjusted profile,
  with drawdowns of a fifth to a quarter of buy-and-hold's.

![Funding rates](results/crypto/funding_rates.png)

## Limitations and next steps

- **Survivorship bias:** the universe consists of coins that are still listed
  today. LUNA, FTT and other blow-ups are missing, which flatters long exposure
  and possibly the carry book.
- **Flat cost model:** real costs depend on order size, spread and book depth.
  The next step is to model costs from order-book snapshots and to simulate
  passive (maker) execution with fill probabilities.
- **Bar frequency:** 8h bars cannot capture intraday dynamics. Cross-venue
  funding and basis spreads (Binance vs Bybit vs OKX) are a natural extension.
- **No margin/liquidation model** and no interest on idle collateral.
- **Turnover control:** no-trade bands or a turnover penalty should help carry
  a lot, but I have deliberately *not* tuned that on the out-of-sample period.
  It would need a fresh holdout.

## Cross-check on traditional assets

`run_etf_trend.py` runs the same framework and protocol on an 8-ETF multi-asset
universe (equities, Treasuries, gold, commodities, REITs, 2007 to today, daily
data from Yahoo Finance). The in-sample-selected 6-month long-only trend
strategy reached an out-of-sample (2017+) Sharpe of 0.84 with a -10% max
drawdown, versus 0.83 and -34% for SPY. Results are in [`results/etf/`](results/etf/RESULTS.md).

## Repository layout

```
backtest/
  engine.py        vectorised backtest: execution lag, costs, funding
  metrics.py       performance stats, block bootstrap, PSR, Deflated Sharpe
  strategies.py    TSMOM, funding carry, SMA crossover, rebalancing helpers
  crypto_data.py   Binance perps klines + funding (cached to data/)
  data.py          Yahoo Finance ETF prices (cached to data/)
run_crypto_perps.py  main study  -> results/crypto/
run_etf_trend.py     ETF study   -> results/etf/
tests/               pytest suite
```

## Reproduce

```bash
pip install -r requirements.txt
python run_crypto_perps.py      # downloads ~6 years of 8h data from Binance on first run
python run_etf_trend.py
pytest -q
```

Full tables: [`results/crypto/RESULTS.md`](results/crypto/RESULTS.md).

## References

- Moskowitz, Ooi & Pedersen (2012). *Time series momentum.* Journal of Financial Economics.
- Bailey & López de Prado (2012). *The Sharpe ratio efficient frontier.* Journal of Risk.
- Bailey & López de Prado (2014). *The deflated Sharpe ratio.* Journal of Portfolio Management.
- Künsch (1989). *The jackknife and the bootstrap for general stationary observations.* Annals of Statistics.
