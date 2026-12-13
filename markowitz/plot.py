"""Chart the simulated portfolios and the efficient frontier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from markowitz.performance import drawdowns


def plot_frontier(
    simulated: pd.DataFrame,
    frontier: pd.DataFrame,
    assets: pd.DataFrame,
    *,
    min_vol: tuple[float, float],
    max_sharpe: tuple[float, float],
    risk_free: float,
) -> Figure:
    """Risk (x) against return (y): random portfolios coloured by Sharpe ratio, the frontier,
    each single asset (``assets`` has return and volatility columns, one row per ticker),
    and the optimal portfolios, each given as (volatility, return).

    The capital market line runs from the risk-free rate through the maximum-Sharpe
    portfolio; its slope is that portfolio's Sharpe ratio.
    """
    fig = Figure(figsize=(10, 6.5), layout="constrained")
    ax = fig.add_subplot()
    cloud = ax.scatter(
        simulated["volatility"],
        simulated["return"],
        c=simulated["sharpe"],
        cmap="viridis",
        s=4,
        alpha=0.6,
        linewidths=0,
    )
    fig.colorbar(cloud, ax=ax, label="Sharpe ratio")
    ax.plot(
        frontier["volatility"], frontier["return"], color="black", lw=2, label="Efficient frontier"
    )
    cml_x = [0.0, frontier["volatility"].max()]
    slope = (max_sharpe[1] - risk_free) / max_sharpe[0]
    ax.plot(
        cml_x,
        [risk_free + slope * x for x in cml_x],
        color="grey",
        ls="--",
        lw=1,
        label="Capital market line",
    )
    ax.scatter(
        *min_vol,
        marker="*",
        s=350,
        color="tab:blue",
        edgecolors="black",
        zorder=3,
        label="Minimum volatility",
    )
    ax.scatter(
        *max_sharpe,
        marker="*",
        s=350,
        color="tab:red",
        edgecolors="black",
        zorder=3,
        label="Maximum Sharpe",
    )
    ax.scatter(assets["volatility"], assets["return"], marker="D", s=30, color="black", zorder=3)
    for ticker, row in assets.iterrows():
        ax.annotate(
            ticker, (row["volatility"], row["return"]), xytext=(5, 4), textcoords="offset points"
        )
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Annual expected return")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(f"{len(simulated):,} random portfolios and the efficient frontier")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    return fig


def plot_backtest(daily: pd.DataFrame, weights: pd.DataFrame, weights_label: str) -> Figure:
    """Three panels sharing a time axis: growth of $1 for each strategy, drawdowns, and how
    one strategy's weights changed at each rebalance."""
    fig = Figure(figsize=(11, 10), layout="constrained")
    growth_ax, drawdown_ax, weights_ax = fig.subplots(3, 1, sharex=True, height_ratios=[3, 1.5, 2])

    (1 + daily).cumprod().plot(ax=growth_ax, lw=1.5)
    growth_ax.set_ylabel("Growth of $1")
    growth_ax.set_title("Out-of-sample backtest, rebalanced monthly")

    drawdowns(daily).plot(ax=drawdown_ax, lw=1, legend=False)
    drawdown_ax.set_ylabel("Drawdown")
    drawdown_ax.yaxis.set_major_formatter(PercentFormatter(1.0))

    target = weights.reindex(daily.index, method="ffill").dropna()
    target.plot.area(ax=weights_ax, lw=0, cmap="tab10")
    weights_ax.set_ylabel(f"{weights_label} weights")
    weights_ax.set_ylim(0, 1)
    weights_ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    weights_ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncols=len(weights.columns),
        fontsize="small",
    )
    weights_ax.set_xlabel("")

    for ax in (growth_ax, drawdown_ax, weights_ax):
        ax.grid(alpha=0.3)
    return fig


def plot_sensitivity(grids: dict[str, pd.DataFrame]) -> Figure:
    """One heatmap of Sharpe ratios per strategy, lookback down the side, frequency across."""
    fig = Figure(figsize=(4.2 * len(grids), 4.2), layout="constrained")
    axes = fig.subplots(1, len(grids), squeeze=False)[0]
    values = pd.concat(grids.values()).to_numpy()
    low, high = values.min(), values.max()
    for ax, (name, grid) in zip(axes, grids.items(), strict=True):
        image = ax.imshow(grid.to_numpy(), cmap="viridis", vmin=low, vmax=high, aspect="auto")
        ax.set_xticks(range(len(grid.columns)), grid.columns)
        ax.set_yticks(range(len(grid.index)), [f"{y}y" for y in grid.index])
        for (row, col), value in np.ndenumerate(grid.to_numpy()):
            colour = "black" if value > (low + high) / 2 else "white"
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", color=colour)
        ax.set_title(name)
        ax.set_xlabel("Rebalance")
        ax.set_ylabel("Lookback")
    fig.colorbar(image, ax=axes.tolist(), label="Sharpe ratio")
    return fig
