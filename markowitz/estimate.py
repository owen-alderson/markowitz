"""Estimate expected returns and risk from price history."""

from __future__ import annotations

import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns, (P_t - P_{t-1}) / P_{t-1}. The first day has none and is dropped."""
    return prices.pct_change().dropna()
