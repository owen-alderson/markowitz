"""How much the backtest's result depends on the settings chosen.

Runs the walk-forward backtest for every lookback and rebalance frequency, scores every
configuration over the same dates, and deflates the best result for the number of
configurations tried.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from markowitz.backtest import STRATEGIES, portfolio_returns, walk_forward_weights
from markowitz.estimate import TRADING_DAYS, daily_returns
from markowitz.performance import daily_risk_free, deflated_sharpe
from markowitz.plot import plot_sensitivity
from markowitz.prices import PRICES_CSV, TBILL, TBILL_CSV, load_prices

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


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m markowitz.sensitivity", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--prices", default=PRICES_CSV, help="CSV of daily prices")
    parser.add_argument("--tbill", default=TBILL_CSV, help="CSV of 3-month T-bill yields")
    parser.add_argument(
        "--lookbacks", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="lookbacks in years"
    )
    parser.add_argument(
        "--frequencies", nargs="+", default=list(FREQUENCIES), choices=list(FREQUENCIES),
        help="W weekly, M monthly, Q quarterly",
    )  # fmt: skip
    parser.add_argument("--cost-bps", type=float, default=10.0, help="trading cost per turnover")
    parser.add_argument(
        "--chart", type=Path, default=Path("docs/sensitivity.png"), help="where to save the chart"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    returns = daily_returns(load_prices(args.prices))
    tbill = load_prices(args.tbill)[TBILL]
    strategies = ["max Sharpe", "min volatility"]
    daily, turnover = grid_returns(
        returns, tbill, strategies, args.lookbacks, args.frequencies, args.cost_bps
    )
    summary = grid_summary(daily, turnover, tbill)
    grids = {name: sharpe_grid(summary, name) for name in strategies}

    print(
        f"{len(summary)} configurations, all scored from {daily.index[0]:%Y-%m-%d} to "
        f"{daily.index[-1]:%Y-%m-%d} ({len(daily):,} trading days), the period the longest "
        f"lookback covers. Trading costs {args.cost_bps:g} bps.\n"
    )
    for name, grid in grids.items():
        print(f"{name}: Sharpe ratio by lookback (years) and rebalance frequency")
        print(grid.to_string(float_format="{:.2f}".format), end="\n\n")
    turns = summary[summary["strategy"] == "max Sharpe"].pivot_table(
        index="lookback", columns="frequency", values="turnover"
    )[grids["max Sharpe"].columns]
    print("max Sharpe: turnover a year")
    print(turns.to_string(float_format="{:.0%}".format), end="\n\n")

    excess = daily.sub(daily_risk_free(tbill, daily.index), axis=0)
    per_day = excess.mean() / excess.std()  # per-period Sharpe ratios, as the formulas need
    best = per_day.idxmax()
    n = len(per_day)
    paper = deflated_sharpe(excess[best], per_day.var(), n)
    unskilled = deflated_sharpe(excess[best], 1 / (len(excess) - 1), n)
    strategy, lookback, frequency = best
    print(
        f"Best: {strategy}, {lookback}-year lookback, rebalanced {frequency}, "
        f"Sharpe {per_day[best] * np.sqrt(TRADING_DAYS):.2f}."
    )
    print("Probability that its true Sharpe ratio is above zero, after allowing for having")
    print(f"picked it as the best of {n} (deflated Sharpe ratio; 0.95 is the usual bar):")
    print(f"  {paper:.2f}  against the spread of Sharpe ratios across these {n} configurations")
    print(f"  {unskilled:.2f}  against the best of {n} strategies with no skill at all")

    fig = plot_sensitivity(grids)
    args.chart.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.chart, dpi=150)
    print(f"\nChart saved to {args.chart}")


if __name__ == "__main__":
    main()
