"""Walk-forward (out-of-sample) backtest.

At the end of every month, estimate the inputs from the trailing few years only, choose the
weights, and hold them through the next month. Every return the backtest reports was earned
after the weights were chosen, so none of it is fitted to the data it is scored on.
"""

from __future__ import annotations

import pandas as pd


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
