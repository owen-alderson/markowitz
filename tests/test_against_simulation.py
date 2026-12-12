"""The optimizer should never be beaten by any of the random portfolios on the real data."""

from pathlib import Path

import numpy as np
import pytest

from markowitz.estimate import covariance_matrix, daily_returns, expected_returns
from markowitz.optimize import efficient_frontier, max_sharpe, min_volatility
from markowitz.portfolio import portfolio_performance
from markowitz.prices import load_prices
from markowitz.simulate import simulate_portfolios

DATA = Path(__file__).resolve().parents[1] / "data" / "prices.csv"
RISK_FREE = 0.02


@pytest.fixture(scope="module")
def inputs():
    returns = daily_returns(load_prices(DATA))
    mu, cov = expected_returns(returns), covariance_matrix(returns)
    return mu, cov, simulate_portfolios(mu, cov, RISK_FREE, n=5_000, seed=0)


def test_min_volatility_beats_every_simulated_portfolio(inputs):
    mu, cov, simulated = inputs
    _, vol, _ = portfolio_performance(min_volatility(cov), mu, cov)
    assert vol <= simulated["volatility"].min()


def test_max_sharpe_beats_every_simulated_portfolio(inputs):
    mu, cov, simulated = inputs
    _, _, sharpe = portfolio_performance(max_sharpe(mu, cov, RISK_FREE), mu, cov, RISK_FREE)
    assert sharpe >= simulated["sharpe"].max()


def test_no_simulated_portfolio_lies_left_of_the_frontier(inputs):
    mu, cov, simulated = inputs
    frontier = efficient_frontier(mu, cov, points=40)
    upper = simulated["return"] >= frontier["return"].iloc[0]  # the frontier's half of the cloud
    lowest_vol = np.interp(
        simulated.loc[upper, "return"], frontier["return"], frontier["volatility"]
    )
    # Linear interpolation between frontier points slightly overstates the curve's volatility.
    assert (simulated.loc[upper, "volatility"] >= lowest_vol - 1e-3).all()
