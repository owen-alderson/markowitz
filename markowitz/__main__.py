"""Command line: estimate, simulate, optimise and report.

python -m markowitz [--portfolios 10000] [--seed 0] [--risk-free 0.02]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from markowitz.estimate import covariance_matrix, daily_returns, expected_returns
from markowitz.optimize import efficient_frontier, max_sharpe, min_volatility
from markowitz.plot import plot_frontier
from markowitz.portfolio import portfolio_performance
from markowitz.prices import PRICES_CSV, TBILL, TBILL_CSV, load_prices, risk_free_rate
from markowitz.simulate import best_simulated, simulate_portfolios


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="markowitz", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--prices", default=PRICES_CSV, help="CSV of daily prices, one column per asset"
    )
    parser.add_argument(
        "--tbill", default=TBILL_CSV, help="CSV of 3-month T-bill yields in percent"
    )
    parser.add_argument(
        "--risk-free",
        type=float,
        help="annual risk-free rate as a decimal (default: mean T-bill yield)",
    )
    parser.add_argument(
        "--portfolios", type=int, default=10_000, help="random portfolios to simulate"
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed, for reproducible results")
    parser.add_argument(
        "--points", type=int, default=50, help="points along the efficient frontier"
    )
    parser.add_argument(
        "--chart", type=Path, default=Path("docs/frontier.png"), help="where to save the chart"
    )
    return parser.parse_args(argv)


def pct(x: float) -> str:
    return f"{x:.2%}"


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    prices = load_prices(args.prices)
    returns = daily_returns(prices)
    mu, cov = expected_returns(returns), covariance_matrix(returns)
    if args.risk_free is None:
        tbill = load_prices(args.tbill)[TBILL]
        rf = risk_free_rate(tbill.loc[prices.index[0] : prices.index[-1]])
    else:
        rf = args.risk_free

    print(
        f"{len(mu)} assets, {len(prices):,} trading days "
        f"({prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}), risk-free rate {pct(rf)}\n"
    )

    vol = pd.Series(np.sqrt(np.diag(cov)), index=mu.index)
    assets = pd.DataFrame({"return": mu, "volatility": vol, "sharpe": (mu - rf) / vol})
    print("Each asset, annualised")
    print(
        assets.to_string(formatters={"return": pct, "volatility": pct, "sharpe": "{:.2f}".format})
    )

    simulated = simulate_portfolios(mu, cov, rf, n=args.portfolios, seed=args.seed)
    sim_min_vol, sim_max_sharpe = best_simulated(simulated)
    weights = pd.DataFrame(
        {
            "min vol (solved)": min_volatility(cov),
            "min vol (simulated)": sim_min_vol[mu.index],
            "max Sharpe (solved)": max_sharpe(mu, cov, rf),
            "max Sharpe (simulated)": sim_max_sharpe[mu.index],
        }
    )
    stats = pd.DataFrame(
        [portfolio_performance(w, mu, cov, rf) for w in weights.T.to_numpy()],
        index=weights.columns,
        columns=["return", "volatility", "sharpe"],
    )
    print(f"\nOptimal portfolios (simulated = best of {args.portfolios:,} random portfolios)")
    print(stats.to_string(formatters={"return": pct, "volatility": pct, "sharpe": "{:.3f}".format}))
    print("\nWeights")
    print(weights.to_string(float_format=lambda x: f"{x:.1%}"))

    fig = plot_frontier(
        simulated,
        efficient_frontier(mu, cov, points=args.points),
        assets,
        min_vol=(
            stats.loc["min vol (solved)", "volatility"],
            stats.loc["min vol (solved)", "return"],
        ),
        max_sharpe=(
            stats.loc["max Sharpe (solved)", "volatility"],
            stats.loc["max Sharpe (solved)", "return"],
        ),
        risk_free=rf,
    )
    args.chart.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.chart, dpi=150)
    print(f"\nChart saved to {args.chart}")


if __name__ == "__main__":
    main()
