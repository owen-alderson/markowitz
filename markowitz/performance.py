"""Performance statistics for daily return series, one column per strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from markowitz.estimate import TRADING_DAYS


def daily_risk_free(tbill_yield: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """The T-bill yield (annual, in percent) as a daily rate on each day of ``index``."""
    return (tbill_yield / 100 / TRADING_DAYS).reindex(index, method="ffill")


def drawdowns(daily: pd.DataFrame) -> pd.DataFrame:
    """How far each strategy is below its previous peak, from the $1 it started with."""
    wealth = (1 + daily).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1


def summary(daily: pd.DataFrame, rf_daily: pd.Series) -> pd.DataFrame:
    """Compound annual growth, volatility, Sharpe ratio and worst drawdown of each strategy."""
    wealth = (1 + daily).cumprod()
    years = len(daily) / TRADING_DAYS
    excess = daily.sub(rf_daily, axis=0)
    return pd.DataFrame(
        {
            "CAGR": wealth.iloc[-1] ** (1 / years) - 1,
            "volatility": daily.std() * np.sqrt(TRADING_DAYS),
            "Sharpe": excess.mean() / excess.std() * np.sqrt(TRADING_DAYS),
            "max drawdown": drawdowns(daily).min(),
        }
    )


def calendar_year_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """Each strategy's compound return in each calendar year."""
    return (1 + daily).groupby(daily.index.year.rename("year")).prod() - 1


def bootstrap_sharpe(
    excess: pd.DataFrame, block: int = 21, samples: int = 2_000, seed: int = 0
) -> pd.DataFrame:
    """Each strategy's Sharpe ratio over resampled histories, one row per resample.

    ``excess`` holds daily returns over the risk-free rate, one column per strategy. Each
    resampled history is as long as the original and is built from randomly chosen runs of
    ``block`` consecutive days, which keeps short-run patterns such as calm and stormy weeks.
    Every column is resampled with the same days, so the gap between two strategies can be
    read off the same rows.
    """
    rng = np.random.default_rng(seed)
    x, n = excess.to_numpy(), len(excess)
    ratios = np.empty((samples, x.shape[1]))
    for i in range(samples):
        starts = rng.integers(0, n - block, n // block + 1)
        sample = x[np.concatenate([np.arange(s, s + block) for s in starts])[:n]]
        ratios[i] = sample.mean(axis=0) / sample.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)
    return pd.DataFrame(ratios, columns=excess.columns)


def intervals(resampled: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """The central ``level`` range of each column, as low and high columns."""
    tail = (1 - level) / 2
    return resampled.quantile([tail, 1 - tail]).T.set_axis(["low", "high"], axis=1)


EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(sharpe_variance: float, n_trials: int) -> float:
    """The best Sharpe ratio expected from ``n_trials`` strategies with no skill at all.

    Bailey & Lopez de Prado (2014). ``sharpe_variance`` is the variance of the trials'
    Sharpe estimates; both are per period, not annualised. Trying more configurations raises
    the bar a result has to clear before it means anything.
    """
    g = EULER_GAMMA
    return float(
        np.sqrt(sharpe_variance)
        * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    )


def probabilistic_sharpe(
    sharpe: float, benchmark: float, observations: int, skew: float, kurtosis: float
) -> float:
    """Probability that the true per-period Sharpe ratio is above ``benchmark``.

    Bailey & Lopez de Prado (2012). Skewed or fat-tailed returns make a Sharpe estimate less
    reliable, so they lower the probability. ``kurtosis`` is the raw kurtosis (3 for a normal
    distribution). With ``benchmark`` set by ``expected_max_sharpe`` this is the deflated Sharpe
    ratio.
    """
    spread = np.sqrt(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2)
    return float(norm.cdf((sharpe - benchmark) * np.sqrt(observations - 1) / spread))


def deflated_sharpe(excess: pd.Series, sharpe_variance: float, n_trials: int) -> float:
    """Probability that ``excess`` (daily returns over cash) has a true Sharpe ratio above zero,
    after allowing for having picked it as the best of ``n_trials`` configurations."""
    sharpe = excess.mean() / excess.std()
    return probabilistic_sharpe(
        sharpe,
        expected_max_sharpe(sharpe_variance, n_trials),
        len(excess),
        excess.skew(),
        excess.kurt() + 3,  # pandas gives excess kurtosis
    )
