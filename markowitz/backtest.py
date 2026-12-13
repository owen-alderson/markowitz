"""Walk-forward (out-of-sample) backtest.

At the end of every month, estimate the inputs from the trailing few years only, choose the
weights, and hold them through the next month. Every return the backtest reports was earned
after the weights were chosen, so none of it is fitted to the data it is scored on.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from markowitz.estimate import TRADING_DAYS, covariance_matrix, daily_returns, expected_returns
from markowitz.optimize import max_sharpe, min_volatility
from markowitz.performance import (
    bootstrap_sharpe,
    calendar_year_returns,
    daily_risk_free,
    intervals,
    summary,
)
from markowitz.plot import plot_backtest
from markowitz.prices import PRICES_CSV, TBILL, TBILL_CSV, load_prices, risk_free_rate


def sixty_forty(assets: pd.Index) -> pd.Series:
    """60% SPY and 40% TLT, the classic stock-bond benchmark.

    A fairer yardstick than stocks alone for a portfolio that also holds bonds and gold.
    """
    missing = sorted({"SPY", "TLT"} - set(assets))
    if missing:
        raise ValueError(f"the 60/40 benchmark needs SPY and TLT; missing {', '.join(missing)}")
    return pd.Series({"SPY": 0.6, "TLT": 0.4}).reindex(assets, fill_value=0.0)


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
    "60/40": lambda window, rf: sixty_forty(window.columns),
}


def rebalance_dates(
    returns: pd.DataFrame, lookback_years: int, frequency: str = "M"
) -> pd.DatetimeIndex:
    """The last trading day of each period (``"W"`` week, ``"M"`` month, ``"Q"`` quarter),
    once ``lookback_years`` of history exist.

    The final day of the data is left out: there is nothing after it to hold through.
    """
    period_ends = returns.groupby(returns.index.to_period(frequency)).tail(1).index
    first_allowed = returns.index[0] + pd.DateOffset(years=lookback_years)
    return period_ends[(period_ends >= first_allowed) & (period_ends < returns.index[-1])]


def trailing_window(returns: pd.DataFrame, date: pd.Timestamp, years: int) -> pd.DataFrame:
    """The ``years`` of returns up to and including ``date``, and nothing after it."""
    start = date - pd.DateOffset(years=years)
    return returns.loc[(returns.index > start) & (returns.index <= date)]


def walk_forward_weights(
    returns: pd.DataFrame,
    tbill_yield: pd.Series,
    strategy: Strategy,
    lookback_years: int,
    frequency: str = "M",
) -> pd.DataFrame:
    """The weights ``strategy`` picks on each rebalance date, one row per date.

    The risk-free rate is the average T-bill yield over the same trailing window.
    """
    rows = {}
    for date in rebalance_dates(returns, lookback_years, frequency):
        window = trailing_window(returns, date, lookback_years)
        rf = risk_free_rate(tbill_yield.loc[window.index[0] : date])
        rows[date] = strategy(window, rf)
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Date")


def holding_periods(returns: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """For each day, the rebalance date whose weights are held: the latest one before that day.

    Weights chosen at a day's close earn returns from the next day on. Days before the first
    rebalance are left out.
    """
    dates = pd.Series(weights.index, index=weights.index)
    return dates.reindex(returns.index, method="ffill").shift(1).dropna()


def _hold(period_returns: pd.DataFrame, weights: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Buy ``weights`` and hold them, letting them drift with prices.

    Returns the daily portfolio returns and the drifted weights at the end of the period.
    """
    growth = (1 + period_returns).cumprod()  # what $1 in each asset has grown to
    value = growth @ weights
    daily = value.pct_change()
    daily.iloc[0] = value.iloc[0] - 1
    return daily, weights * growth.iloc[-1] / value.iloc[-1]


def portfolio_returns(
    returns: pd.DataFrame, weights: pd.DataFrame, cost_bps: float = 0.0
) -> tuple[pd.Series, pd.Series]:
    """Daily returns of a portfolio rebalanced to ``weights`` on each of its dates, and its
    turnover on each date.

    Turnover is the fraction of the portfolio bought plus sold to get from the drifted weights
    back to the targets (the first purchase, from cash, is 1). Trading costs of ``cost_bps``
    basis points per unit of turnover come out of the first day of each holding period.
    """
    held = holding_periods(returns, weights)
    drifted = pd.Series(0.0, index=weights.columns)  # start in cash
    pieces, turnover = [], {}
    for date, period in returns.loc[held.index].groupby(held):
        target = weights.loc[date]
        turnover[date] = (target - drifted).abs().sum()
        daily, drifted = _hold(period, target)
        daily.iloc[0] = (1 + daily.iloc[0]) * (1 - cost_bps / 10_000 * turnover[date]) - 1
        pieces.append(daily)
    return pd.concat(pieces), pd.Series(turnover, name="turnover")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m markowitz.backtest", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--prices", default=PRICES_CSV, help="CSV of daily prices, one column per asset"
    )
    parser.add_argument(
        "--tbill", default=TBILL_CSV, help="CSV of 3-month T-bill yields in percent"
    )
    parser.add_argument(
        "--lookback-years", type=int, default=3, help="years of history behind each estimate"
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=10.0,
        help="trading cost per unit of turnover, in basis points",
    )
    parser.add_argument(
        "--chart", type=Path, default=Path("docs/backtest.png"), help="where to save the chart"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    returns = daily_returns(load_prices(args.prices))
    tbill = load_prices(args.tbill)[TBILL]

    weights = {
        name: walk_forward_weights(returns, tbill, strategy, args.lookback_years)
        for name, strategy in STRATEGIES.items()
    }
    # For contrast: the max-Sharpe weights solved on the whole sample, which no one could have
    # known in advance, held over the same period.
    hindsight = max_sharpe(
        expected_returns(returns), covariance_matrix(returns), risk_free_rate(tbill)
    )
    dates = weights["max Sharpe"].index
    weights["max Sharpe (hindsight)"] = pd.DataFrame([hindsight] * len(dates), index=dates)

    results = {name: portfolio_returns(returns, w, args.cost_bps) for name, w in weights.items()}
    daily = pd.DataFrame({name: daily for name, (daily, _) in results.items()})
    years = len(daily) / TRADING_DAYS
    # The first purchase from cash is not trading, so it is left out of annual turnover.
    turnover = pd.Series({name: t.iloc[1:].sum() / years for name, (_, t) in results.items()})

    print(
        f"Out of sample: {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d} "
        f"({len(daily):,} trading days). Weights re-estimated at each month end from the "
        f"trailing {args.lookback_years} years; trading costs {args.cost_bps:g} bps.\n"
    )
    rf_daily = daily_risk_free(tbill, daily.index)
    resampled = bootstrap_sharpe(daily.sub(rf_daily, axis=0))
    ranges = intervals(resampled)
    table = summary(daily, rf_daily).assign(turnover=turnover)
    table.insert(
        table.columns.get_loc("Sharpe") + 1,
        "Sharpe 95% CI",
        ranges["low"].map("{:.2f}".format) + " to " + ranges["high"].map("{:.2f}".format),
    )
    pct = "{:.1%}".format
    print(
        table.to_string(
            formatters={
                "CAGR": pct,
                "volatility": pct,
                "Sharpe": "{:.2f}".format,
                "max drawdown": pct,
                "turnover": "{:.0%} a year".format,
            }
        )
    )
    print("\nThe hindsight row uses weights solved on all the data, so it is not a real strategy.")
    print(
        "Confidence intervals come from 2,000 resampled histories built from runs of 21 trading "
        "days."
    )

    gaps = resampled.drop(columns="SPY only").sub(resampled["SPY only"], axis=0)
    gap_ranges = intervals(gaps)
    gap_table = pd.DataFrame(
        {
            "gap": table["Sharpe"].drop("SPY only") - table.loc["SPY only", "Sharpe"],
            "95% CI": gap_ranges["low"].map("{:+.2f}".format)
            + " to "
            + gap_ranges["high"].map("{:+.2f}".format),
            "SPY ahead": (gaps <= 0).mean(),
        }
    )
    print(
        "\nSharpe ratio minus SPY's, and how often SPY comes out ahead in the resampled histories"
    )
    print(gap_table.to_string(formatters={"gap": "{:+.2f}".format, "SPY ahead": "{:.0%}".format}))
    print("\nCalendar-year returns")
    print(calendar_year_returns(daily).to_string(float_format=pct))

    fig = plot_backtest(daily[list(STRATEGIES)], weights["max Sharpe"], "max Sharpe")
    args.chart.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.chart, dpi=150)
    print(f"\nChart saved to {args.chart}")


if __name__ == "__main__":
    main()
