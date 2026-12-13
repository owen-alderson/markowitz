"""How much the backtest's result depends on the settings chosen.

Runs the walk-forward backtest for every lookback and rebalance frequency, scores every
configuration over the same dates, and deflates the best result for the number of
configurations tried.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from markowitz.backtest import STRATEGIES, portfolio_returns, walk_forward_weights
from markowitz.estimate import TRADING_DAYS
from markowitz.performance import daily_risk_free

FREQUENCIES = {"W": "weekly", "M": "monthly", "Q": "quarterly"}


def grid_returns(
    returns: pd.DataFrame,
    tbill_yield: pd.Series,
    strategies: Sequence[str],
    lookbacks: Sequence[int],
    frequencies: Sequence[str],
    cost_bps: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily returns and turnover of every configuration, over the dates they all cover.

    Columns are a (strategy, lookback, frequency) MultiIndex. Longer lookbacks start later,
    so every configuration is cut to the period the longest one covers; otherwise they would
    be scored on different markets.
    """
    daily, turnover = {}, {}
    for strategy in strategies:
        for lookback in lookbacks:
            for frequency in frequencies:
                weights = walk_forward_weights(
                    returns, tbill_yield, STRATEGIES[strategy], lookback, frequency
                )
                key = (strategy, lookback, FREQUENCIES[frequency])
                daily[key], turnover[key] = portfolio_returns(returns, weights, cost_bps)
    names = ["strategy", "lookback", "frequency"]
    daily = pd.DataFrame(daily).rename_axis(columns=names).dropna()
    turnover = pd.DataFrame(turnover).rename_axis(columns=names)
    return daily, turnover.loc[turnover.index >= daily.index[0]]


def grid_summary(
    daily: pd.DataFrame, turnover: pd.DataFrame, tbill_yield: pd.Series
) -> pd.DataFrame:
    """One row per configuration: annual Sharpe ratio, growth and turnover."""
    excess = daily.sub(daily_risk_free(tbill_yield, daily.index), axis=0)
    years = len(daily) / TRADING_DAYS
    return pd.DataFrame(
        {
            "Sharpe": excess.mean() / excess.std() * np.sqrt(TRADING_DAYS),
            "CAGR": (1 + daily).prod() ** (1 / years) - 1,
            "turnover": turnover.sum() / years,
        }
    ).reset_index()


def sharpe_grid(summary: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Sharpe ratios for one strategy: lookback down the side, rebalance frequency across."""
    table = summary[summary["strategy"] == strategy].pivot_table(
        index="lookback", columns="frequency", values="Sharpe"
    )
    return table[[f for f in FREQUENCIES.values() if f in table.columns]]
