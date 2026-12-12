"""Simulate random long-only portfolios."""

from __future__ import annotations

import numpy as np
import pandas as pd

from markowitz.portfolio import portfolio_performance


def random_weights(n_portfolios: int, n_assets: int, rng: np.random.Generator) -> np.ndarray:
    """Random long-only weights, each row summing to 1.

    Drawn from a flat Dirichlet distribution, which is uniform over every possible
    weighting. Normalising independent uniform draws (w / w.sum()) would not be: it
    crowds portfolios toward equal weights and rarely produces concentrated ones.
    """
    return rng.dirichlet(np.ones(n_assets), size=n_portfolios)


def simulate_portfolios(
    mu: pd.Series, cov: pd.DataFrame, risk_free: float, n: int = 10_000, seed: int = 0
) -> pd.DataFrame:
    """Score ``n`` random portfolios: one row each, with return, volatility, Sharpe and weights."""
    weights = random_weights(n, len(mu), np.random.default_rng(seed))
    ret, vol, sharpe = portfolio_performance(weights, mu, cov, risk_free)
    scores = pd.DataFrame({"return": ret, "volatility": vol, "sharpe": sharpe})
    return pd.concat([scores, pd.DataFrame(weights, columns=mu.index)], axis=1)


def best_simulated(portfolios: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The simulated portfolios with the lowest volatility and the highest Sharpe ratio."""
    min_vol = portfolios.loc[portfolios["volatility"].idxmin()]
    max_sharpe = portfolios.loc[portfolios["sharpe"].idxmax()]
    return min_vol, max_sharpe
