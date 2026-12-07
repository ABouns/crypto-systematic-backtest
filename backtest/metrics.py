"""Performance statistics, including inference on the Sharpe ratio."""
import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649


def max_drawdown(returns):
    equity = (1 + returns).cumprod()
    return (equity / equity.cummax() - 1).min()


def sharpe(returns, periods=TRADING_DAYS):
    """Annualised Sharpe ratio (zero risk-free rate)."""
    sd = returns.std()
    return np.nan if sd == 0 else returns.mean() / sd * np.sqrt(periods)


def summary(returns, turnover=None, periods=TRADING_DAYS):
    """Standard performance table. `periods` = bars per year (252 daily, 1095 for 8h crypto)."""
    years = len(returns) / periods
    total = (1 + returns).prod()
    cagr = total ** (1 / years) - 1
    vol = returns.std() * np.sqrt(periods)
    downside = returns[returns < 0].std() * np.sqrt(periods)
    mdd = max_drawdown(returns)
    out = {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe(returns, periods),
        "Sortino": returns.mean() * periods / downside if downside > 0 else np.nan,
        "Max drawdown": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Skew": stats.skew(returns),
        "Excess kurtosis": stats.kurtosis(returns),
    }
    if turnover is not None:
        out["Annual turnover"] = turnover.mean() * periods
    return pd.Series(out)


def block_bootstrap_sharpe_ci(returns, n_boot=2000, block=21, alpha=0.05, seed=0,
                              periods=TRADING_DAYS):
    """Percentile CI for the annualised Sharpe using a moving-block bootstrap.

    Blocks of `block` days preserve short-range autocorrelation and
    volatility clustering that an iid bootstrap would destroy.
    """
    rng = np.random.default_rng(seed)
    r = returns.to_numpy()
    T = len(r)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :T]
    samples = r[idx]
    sr = samples.mean(axis=1) / samples.std(axis=1, ddof=1) * np.sqrt(periods)
    return np.quantile(sr, [alpha / 2, 1 - alpha / 2])


def probabilistic_sharpe(returns, sr_benchmark=0.0):
    """P(true Sharpe > sr_benchmark), Bailey & López de Prado (2012).

    Works on per-period (non-annualised) Sharpe ratios and corrects the
    standard error for skewness and kurtosis of the returns.
    """
    r = returns.to_numpy()
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    se = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (T - 1))
    return stats.norm.cdf((sr - sr_benchmark) / se)


def deflated_sharpe(returns, trial_sharpes):
    """Deflated Sharpe ratio, Bailey & López de Prado (2014).

    `trial_sharpes` are the per-period Sharpe ratios of *every* configuration
    tried during the search. The benchmark SR0 is the expected maximum Sharpe
    among that many trials if all of them had zero true skill.
    """
    trial_sharpes = np.asarray(trial_sharpes)
    N = len(trial_sharpes)
    if N < 2:
        return probabilistic_sharpe(returns, 0.0)
    sd = trial_sharpes.std(ddof=1)
    sr0 = sd * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / N)
                + EULER_GAMMA * stats.norm.ppf(1 - 1 / (N * np.e)))
    return probabilistic_sharpe(returns, sr0)
