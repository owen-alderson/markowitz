"""Walk-forward (out-of-sample) backtest.

At the end of every month, estimate the inputs from the trailing few years only, choose the
weights, and hold them through the next month. Every return the backtest reports was earned
after the weights were chosen, so none of it is fitted to the data it is scored on.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from markowitz.estimate import covariance_matrix, expected_returns
from markowitz.optimize import max_sharpe, min_volatility
from markowitz.prices import risk_free_rate

# A strategy turns a window of past daily returns and a risk-free rate into weights.
Strategy = Callable[[pd.DataFrame, float], pd.Series]

STRATEGIES: dict[str, Strategy] = {
    "max Sharpe": lambda window, rf: max_sharpe(
        expected_returns(window), covariance_matrix(window), rf
    ),
    "min volatility": lambda window, rf: min_volatility(covariance_matrix(window)),
    "equal weight": lambda window, rf: pd.Series(1 / window.shape[1], index=window.columns),
    "SPY only": lambda window, rf: pd.Series(
        window.columns == "SPY", index=window.columns, dtype=float
    ),
}


def rebalance_dates(returns: pd.DataFrame, lookback_years: int) -> pd.DatetimeIndex:
    """The last trading day of each month, once ``lookback_years`` of history exist.

    The final day of the data is left out: there is nothing after it to hold through.
    """
    month_ends = returns.groupby(returns.index.to_period("M")).tail(1).index
    first_allowed = returns.index[0] + pd.DateOffset(years=lookback_years)
    return month_ends[(month_ends >= first_allowed) & (month_ends < returns.index[-1])]


def trailing_window(returns: pd.DataFrame, date: pd.Timestamp, years: int) -> pd.DataFrame:
    """The ``years`` of returns up to and including ``date``, and nothing after it."""
    start = date - pd.DateOffset(years=years)
    return returns.loc[(returns.index > start) & (returns.index <= date)]


def walk_forward_weights(
    returns: pd.DataFrame, tbill_yield: pd.Series, strategy: Strategy, lookback_years: int
) -> pd.DataFrame:
    """The weights ``strategy`` picks on each rebalance date, one row per date.

    The risk-free rate is the average T-bill yield over the same trailing window.
    """
    rows = {}
    for date in rebalance_dates(returns, lookback_years):
        window = trailing_window(returns, date, lookback_years)
        rf = risk_free_rate(tbill_yield.loc[window.index[0] : date])
        rows[date] = strategy(window, rf)
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Date")
