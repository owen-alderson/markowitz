"""Chart the simulated portfolios and the efficient frontier."""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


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
