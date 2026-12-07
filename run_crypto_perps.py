"""Walk-forward study of two systematic strategies on Binance USDT-M perpetuals.

Strategies
  * Time-series momentum (trend): long/short each coin on the sign of its
    past return, sized by inverse volatility.
  * Funding carry: dollar-neutral, short the coins whose perps pay the highest
    funding, long the lowest. Funding is booked in the PnL every 8 hours.

Protocol
  1. Grid-search each strategy family on the in-sample window only.
  2. Score the winners with the Deflated Sharpe Ratio, which accounts for
     every configuration that was tried.
  3. Freeze parameters and evaluate out of sample, decomposing PnL into
     price, funding and trading costs, and stress-testing the cost assumption.

Usage:  python run_crypto_perps.py [--refresh]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.crypto_data import load_perp_panel
from backtest.engine import run_backtest
from backtest.metrics import (block_bootstrap_sharpe_ci, deflated_sharpe,
                              probabilistic_sharpe, summary)
from backtest.strategies import BARS_PER_DAY, crypto_tsmom, funding_carry

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT", "DOGEUSDT",
           "LTCUSDT", "LINKUSDT", "DOTUSDT", "AVAXUSDT", "TRXUSDT", "BCHUSDT", "ATOMUSDT"]
DATA_START = "2020-06-01"                       # ~6 months of warm-up for signals
IS_START, IS_END = "2021-01-01", "2023-12-31"
OOS_START = "2024-01-01"
PERIODS = 365 * BARS_PER_DAY                    # 8h bars per year
COST_BPS = 5.0                                  # ~ Binance taker fee + a little slippage
BOOT_BLOCK = 21 * BARS_PER_DAY
OUT = Path(__file__).parent / "results" / "crypto"

TSMOM_GRID = [dict(lookback_days=lb, long_only=lo)
              for lb in [7, 14, 30, 60, 90] for lo in [False, True]]
CARRY_GRID = [dict(window_days=wd, n_side=n) for wd in [1, 3, 7, 14] for n in [2, 3, 4]]


def ann_sharpe(r):
    return r.mean() / r.std() * np.sqrt(PERIODS)


def search(prices, funding):
    rows, trials = [], {}
    for params in TSMOM_GRID:
        w = crypto_tsmom(prices, **params)
        r = run_backtest(prices, w, COST_BPS, funding).returns.loc[IS_START:IS_END]
        name = f"TSMOM {params['lookback_days']}d {'long-only' if params['long_only'] else 'L/S'}"
        trials[name] = r
        rows.append({"family": "tsmom", "name": name, **params, "IS Sharpe": ann_sharpe(r)})
    for params in CARRY_GRID:
        w = funding_carry(funding, prices, **params)
        r = run_backtest(prices, w, COST_BPS, funding).returns.loc[IS_START:IS_END]
        name = f"Carry {params['window_days']}d top/bottom {params['n_side']}"
        trials[name] = r
        rows.append({"family": "carry", "name": name, **params, "IS Sharpe": ann_sharpe(r)})
    grid = pd.DataFrame(rows).sort_values("IS Sharpe", ascending=False).reset_index(drop=True)
    return grid, trials


def pnl_breakdown(res, start):
    yrs = len(res.returns.loc[start:]) / PERIODS
    return pd.Series({
        "Price PnL / yr": res.gross_returns.loc[start:].sum() / yrs,
        "Funding PnL / yr": res.funding.loc[start:].sum() / yrs,
        "Costs / yr": -res.costs.loc[start:].sum() / yrs,
    })


def pct(x):
    return f"{x:.1%}"


def fmt(df):
    pct_cols = {"CAGR", "Volatility", "Max drawdown", "Price PnL / yr", "Funding PnL / yr",
                "Costs / yr"}
    out = df.copy().astype(object)
    for c in out.columns:
        f = pct if c in pct_cols else (lambda x: f"{x:.2f}")
        out[c] = df[c].map(f)
    return out


def main(refresh=False):
    OUT.mkdir(parents=True, exist_ok=True)
    prices, funding, _ = load_perp_panel(SYMBOLS, start=DATA_START, refresh=refresh)
    print(f"Data: {prices.index[0]} to {prices.index[-1]}, {len(prices)} bars, "
          f"{prices.shape[1]} perps")

    # 1. In-sample search
    grid, trials = search(prices, funding)
    grid.to_csv(OUT / "grid_search_in_sample.csv", index=False)
    print("\nIn-sample grid (top 8 of", len(grid), "):\n",
          grid[["name", "IS Sharpe"]].head(8).to_string(index=False))

    # 2. Multiple-testing diagnostics on the winner of each family
    all_sr = [r.mean() / r.std() for r in trials.values()]
    best = {fam: grid[grid.family == fam].iloc[0] for fam in ["tsmom", "carry"]}
    diag = pd.DataFrame({
        b["name"]: {"IS Sharpe (ann.)": b["IS Sharpe"],
                    "PSR (SR > 0)": probabilistic_sharpe(trials[b["name"]]),
                    "Deflated Sharpe": deflated_sharpe(trials[b["name"]], all_sr)}
        for b in best.values()}).T
    diag.to_csv(OUT / "selection_diagnostics.csv")
    print(f"\nSelection diagnostics ({len(all_sr)} trials):\n", diag.round(3).to_string())

    # 3. Frozen parameters, out of sample
    t, c = best["tsmom"], best["carry"]
    w_tsmom = crypto_tsmom(prices, lookback_days=int(t.lookback_days), long_only=bool(t.long_only))
    w_carry = funding_carry(funding, prices, window_days=int(c.window_days), n_side=int(c.n_side))
    btc = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    btc["BTCUSDT"] = 1.0
    ew = prices.notna().astype(float)
    ew = ew.div(ew.sum(axis=1), axis=0)
    strategies = {
        t["name"]: w_tsmom,
        c["name"]: w_carry,
        "50/50 blend": 0.5 * w_tsmom + 0.5 * w_carry,
        "BTC perp buy & hold": btc,
        "Equal-weight long basket": ew,
    }

    rows, curves, results = {}, {}, {}
    for name, w in strategies.items():
        res = run_backtest(prices, w, COST_BPS, funding)
        r = res.returns.loc[OOS_START:]
        s = summary(r, res.turnover.loc[OOS_START:], periods=PERIODS)
        lo, hi = block_bootstrap_sharpe_ci(r, block=BOOT_BLOCK, periods=PERIODS)
        s["Sharpe CI low"], s["Sharpe CI high"] = lo, hi
        s["Corr. to BTC"] = r.corr(prices["BTCUSDT"].pct_change().loc[OOS_START:])
        rows[name] = pd.concat([s, pnl_breakdown(res, OOS_START)])
        curves[name], results[name] = r, res
    oos = pd.DataFrame(rows).T
    oos.to_csv(OUT / "out_of_sample_summary.csv")
    show = ["CAGR", "Volatility", "Sharpe", "Sharpe CI low", "Sharpe CI high", "Max drawdown",
            "Corr. to BTC", "Annual turnover", "Price PnL / yr", "Funding PnL / yr", "Costs / yr"]
    print(f"\nOut of sample ({OOS_START} onwards, {COST_BPS:.0f} bps):\n",
          fmt(oos[show]).to_string())

    # 4. Cost stress test
    cost_rows = {}
    for name in [t["name"], c["name"], "50/50 blend"]:
        for bps in [0, 2, 5, 10, 20]:
            r = run_backtest(prices, strategies[name], bps, funding).returns.loc[OOS_START:]
            cost_rows[(name, f"{bps} bps")] = {"CAGR": (1 + r).prod() ** (PERIODS / len(r)) - 1,
                                               "Sharpe": ann_sharpe(r)}
    costs = pd.DataFrame(cost_rows).T
    costs.to_csv(OUT / "cost_sensitivity.csv")
    print("\nCost sensitivity (OOS):\n", fmt(costs).to_string())

    # 5. Calendar-year returns (full sample, IS + OOS) for context
    yearly = pd.DataFrame({n: (1 + results[n].returns.loc[IS_START:])
                           .groupby(lambda d: d.year).prod() - 1 for n in strategies})
    yearly.index.name = "Year"
    yearly.to_csv(OUT / "calendar_year_returns.csv")
    print("\nCalendar-year returns:\n", yearly.apply(lambda col: col.map(pct)).to_string())

    plot_equity(curves, OUT / "equity_out_of_sample.png")
    plot_funding(funding, OUT / "funding_rates.png")
    write_markdown(prices, grid, diag, oos[show], costs, yearly)


def plot_equity(curves, path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for name, r in curves.items():
        eq = (1 + r).cumprod()
        style = dict(lw=1.0, alpha=0.6, ls="--") if "hold" in name or "basket" in name else dict(lw=1.6)
        ax1.plot(eq.index, eq, label=name, **style)
        ax2.plot(eq.index, eq / eq.cummax() - 1, **style)
    ax1.set_yscale("log")
    ax1.set_ylabel("Growth of 1 (log)")
    ax1.set_title(f"Binance perps, out of sample from {OOS_START} "
                  f"(net of {COST_BPS:.0f} bps costs, funding included)")
    ax1.legend(fontsize=8, frameon=False)
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_funding(funding, path):
    daily = funding.loc[IS_START:].resample("D").sum() * 365  # annualised daily funding
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(daily.median(axis=1).rolling(7).mean(), lw=1.2, label="Cross-sectional median")
    ax.fill_between(daily.index, daily.quantile(0.1, axis=1).rolling(7).mean(),
                    daily.quantile(0.9, axis=1).rolling(7).mean(), alpha=0.25,
                    label="10th-90th percentile")
    ax.axvline(pd.Timestamp(OOS_START, tz="UTC"), color="k", lw=0.8, ls=":")
    ax.set_ylim(-0.5, 1.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Annualised funding (7d avg)")
    ax.set_title("Funding rates across the universe: the spread the carry strategy harvests")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_markdown(prices, grid, diag, oos, costs, yearly):
    md = [
        "# Crypto perpetuals: results",
        "",
        f"Generated by `run_crypto_perps.py` on Binance 8h data from {prices.index[0].date()} "
        f"to {prices.index[-1].date()}. In-sample {IS_START} to {IS_END}, "
        f"out-of-sample from {OOS_START}.",
        "",
        "## In-sample grid search",
        "", grid.drop(columns=["family"]).round(3).to_markdown(index=False), "",
        "## Selection diagnostics",
        "", diag.round(3).to_markdown(), "",
        "## Out-of-sample summary",
        "", fmt(oos).to_markdown(), "",
        "## Cost sensitivity (out of sample)",
        "", fmt(costs).to_markdown(), "",
        "## Calendar-year returns",
        "", yearly.apply(lambda col: col.map(pct)).to_markdown(), "",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true", help="re-download data from Binance")
    main(p.parse_args().refresh)
