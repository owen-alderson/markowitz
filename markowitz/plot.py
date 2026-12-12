"""Chart the simulated portfolios and the efficient frontier."""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def plot_frontier(simulated: pd.DataFrame, frontier: pd.DataFrame) -> Figure:
    """Risk (x) against return (y): random portfolios coloured by Sharpe ratio, and the frontier."""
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
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Annual expected return")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(f"{len(simulated):,} random portfolios and the efficient frontier")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    return fig
