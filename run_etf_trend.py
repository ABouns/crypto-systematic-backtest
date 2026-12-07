"""Walk-forward backtest of trend-following strategies on a multi-asset ETF universe.

1. Grid-search time-series momentum parameters on the in-sample period only.
2. Judge the in-sample winner with the Deflated Sharpe Ratio (corrects for the
   number of configurations tried).
3. Freeze the chosen parameters and evaluate them out of sample, next to
   simple benchmarks and with several transaction-cost assumptions.

Usage:  python run_etf_trend.py [--refresh]
"""
import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.data import load_prices
from backtest.engine import run_backtest
from backtest.metrics import (block_bootstrap_sharpe_ci, deflated_sharpe,
                              probabilistic_sharpe, summary)
from backtest.strategies import equal_weight, sma_crossover, time_series_momentum

UNIVERSE = {
    "SPY": "US equities", "EFA": "Developed ex-US equities", "EEM": "Emerging equities",
    "IEF": "US 7-10y Treasuries", "TLT": "US 20y+ Treasuries", "GLD": "Gold",
    "DBC": "Commodities", "VNQ": "US REITs",
}
DATA_START = "2007-01-01"   # common history for all ETFs (DBC listed 2006)
IS_START, IS_END = "2008-01-01", "2016-12-31"   # first year is signal warm-up
OOS_START = "2017-01-01"
COST_BPS = 5.0
OUT = Path(__file__).parent / "results" / "etf"

GRID = {
    "lookback_months": [1, 3, 6, 9, 12],
    "vol_window": [20, 60],
    "long_only": [False, True],
}


def grid_search(prices):
    rows, trial_returns = [], {}
    for lb, vw, lo in itertools.product(*GRID.values()):
        w = time_series_momentum(prices, lookback_months=lb, vol_window=vw, long_only=lo)
        r = run_backtest(prices, w, COST_BPS).returns.loc[IS_START:IS_END]
        key = (lb, vw, lo)
        trial_returns[key] = r
        rows.append({"lookback_months": lb, "vol_window": vw, "long_only": lo,
                     "IS Sharpe": r.mean() / r.std() * np.sqrt(252)})
    return pd.DataFrame(rows), trial_returns


def fmt(df):
    pct = ["CAGR", "Volatility", "Max drawdown"]
    out = df.copy().astype(object)
    for c in out.columns:
        if c in pct:
            out[c] = df[c].map(lambda x: f"{x:.1%}")
        else:
            out[c] = df[c].map(lambda x: f"{x:.2f}")
    return out


def main(refresh=False):
    OUT.mkdir(exist_ok=True)
    prices = load_prices(list(UNIVERSE), start=DATA_START, refresh=refresh)
    print(f"Data: {prices.index[0].date()} to {prices.index[-1].date()}, {len(prices)} days")

    # 1. In-sample parameter search
    grid, trial_returns = grid_search(prices)
    grid = grid.sort_values("IS Sharpe", ascending=False).reset_index(drop=True)
    grid.to_csv(OUT / "grid_search_in_sample.csv", index=False)
    best = grid.iloc[0]
    best_key = (int(best.lookback_months), int(best.vol_window), bool(best.long_only))
    print("\nIn-sample grid search (top 5):\n", grid.head().to_string(index=False))

    # 2. How much of the in-sample Sharpe survives multiple-testing correction?
    per_period_sr = [r.mean() / r.std() for r in trial_returns.values()]
    best_is = trial_returns[best_key]
    is_stats = pd.Series({
        "Trials": len(per_period_sr),
        "Best IS Sharpe (ann.)": best["IS Sharpe"],
        "PSR (SR > 0)": probabilistic_sharpe(best_is, 0.0),
        "Deflated Sharpe": deflated_sharpe(best_is, per_period_sr),
    })
    print("\nSelection diagnostics:\n", is_stats.round(3).to_string())

    # 3. Out-of-sample evaluation with parameters frozen
    lb, vw, lo = best_key
    strategies = {
        f"TSMOM ({lb}m, vol{vw}, {'long-only' if lo else 'long/short'})":
            time_series_momentum(prices, lookback_months=lb, vol_window=vw, long_only=lo),
        "TSMOM 12m long/short (textbook)": time_series_momentum(prices, 12),
        "SMA 50/200 crossover": sma_crossover(prices),
        "Equal weight buy & hold": equal_weight(prices),
        "SPY buy & hold": pd.DataFrame({"SPY": 1.0}, index=prices.index)
            .reindex(columns=prices.columns, fill_value=0.0),
    }

    oos_table, oos_returns = {}, {}
    for name, w in strategies.items():
        res = run_backtest(prices, w, COST_BPS)
        r = res.returns.loc[OOS_START:]
        s = summary(r, res.turnover.loc[OOS_START:])
        lo_ci, hi_ci = block_bootstrap_sharpe_ci(r)
        s["Sharpe 95% CI low"], s["Sharpe 95% CI high"] = lo_ci, hi_ci
        oos_table[name], oos_returns[name] = s, r
    oos_table = pd.DataFrame(oos_table).T
    oos_table.to_csv(OUT / "out_of_sample_summary.csv")
    print(f"\nOut-of-sample ({OOS_START} onwards), {COST_BPS:.0f} bps costs:\n",
          fmt(oos_table).to_string())

    # 4. Cost sensitivity of the selected strategy (out of sample)
    chosen_name = list(strategies)[0]
    cost_rows = {}
    for c in [0, 5, 10, 25, 50]:
        r = run_backtest(prices, strategies[chosen_name], c).returns.loc[OOS_START:]
        cost_rows[f"{c} bps"] = summary(r)[["CAGR", "Sharpe", "Max drawdown"]]
    cost_table = pd.DataFrame(cost_rows).T
    cost_table.to_csv(OUT / "cost_sensitivity.csv")
    print("\nCost sensitivity (selected strategy, OOS):\n", fmt(cost_table).to_string())

    plot_equity(oos_returns, OUT / "equity_out_of_sample.png")
    plot_grid(grid, OUT / "grid_search_heatmap.png")
    write_markdown(grid, is_stats, oos_table, cost_table, prices)


def plot_equity(returns, path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for name, r in returns.items():
        eq = (1 + r).cumprod()
        ax1.plot(eq.index, eq, label=name, lw=1.4)
        ax2.plot(eq.index, eq / eq.cummax() - 1, lw=1)
    ax1.set_yscale("log")
    ax1.set_ylabel("Growth of 1 (log)")
    ax1.set_title(f"Out-of-sample performance from {OOS_START} (net of {COST_BPS:.0f} bps costs)")
    ax1.legend(fontsize=8, frameon=False)
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grid(grid, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, lo in zip(axes, [False, True]):
        sub = grid[grid.long_only == lo].pivot(index="vol_window", columns="lookback_months",
                                               values="IS Sharpe")
        im = ax.imshow(sub.values, cmap="RdYlGn", vmin=-0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(range(sub.shape[1]), sub.columns)
        ax.set_yticks(range(sub.shape[0]), sub.index)
        ax.set_xlabel("Lookback (months)")
        ax.set_title("Long-only" if lo else "Long/short")
        for i, j in np.ndindex(sub.shape):
            ax.text(j, i, f"{sub.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    axes[0].set_ylabel("Vol window (days)")
    fig.colorbar(im, ax=axes, label=f"In-sample Sharpe ({IS_START[:4]}-{IS_END[:4]})")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_markdown(grid, is_stats, oos_table, cost_table, prices):
    lines = [
        "# Results",
        "",
        f"Generated by `run_etf_trend.py` on data from {prices.index[0].date()} "
        f"to {prices.index[-1].date()}.",
        "",
        "## In-sample selection",
        "",
        grid.round(3).to_markdown(index=False),
        "",
        is_stats.round(3).to_frame("value").to_markdown(),
        "",
        "## Out-of-sample summary",
        "",
        fmt(oos_table).to_markdown(),
        "",
        "## Cost sensitivity (selected strategy, out of sample)",
        "",
        fmt(cost_table).to_markdown(),
        "",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true", help="re-download prices")
    main(p.parse_args().refresh)
