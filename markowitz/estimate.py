"""Estimate expected returns and risk from price history."""

from __future__ import annotations

import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns, (P_t - P_{t-1}) / P_{t-1}. The first day has none and is dropped."""
    return prices.pct_change().dropna()


def expected_returns(returns: pd.DataFrame, periods: int = TRADING_DAYS) -> pd.Series:
    """Annualised expected return of each asset: the mean daily return times 252.

    This is the arithmetic mean, the quantity mean-variance optimization works with. It is
    higher than the compound (geometric) growth rate, more so for volatile assets.
    """
    return returns.mean() * periods


def covariance_matrix(returns: pd.DataFrame, periods: int = TRADING_DAYS) -> pd.DataFrame:
    """Annualised sample covariance matrix of the assets' daily returns.

    Daily returns are treated as independent from day to day, so variances and covariances
    scale linearly with time: annual = daily * 252.
    """
    return returns.cov() * periods
