import numpy as np
import pandas as pd
import pytest

from markowitz.portfolio import portfolio_performance
from markowitz.simulate import best_simulated, random_weights, simulate_portfolios

MU = pd.Series({"A": 0.10, "B": 0.06, "C": 0.03})
COV = pd.DataFrame(
    [[0.04, 0.006, 0.0], [0.006, 0.0225, 0.0], [0.0, 0.0, 0.01]],
    index=MU.index,
    columns=MU.index,
)


def test_random_weights_are_long_only_and_fully_invested():
    weights = random_weights(1_000, 5, np.random.default_rng(0))
    assert weights.shape == (1_000, 5)
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)


def test_random_weights_are_reproducible_from_the_seed():
    first = random_weights(10, 3, np.random.default_rng(42))
    again = random_weights(10, 3, np.random.default_rng(42))
    other = random_weights(10, 3, np.random.default_rng(7))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_simulate_portfolios_scores_each_weighting():
    portfolios = simulate_portfolios(MU, COV, risk_free=0.02, n=500, seed=1)
    assert list(portfolios.columns) == ["return", "volatility", "sharpe", "A", "B", "C"]
    assert len(portfolios) == 500
    row = portfolios.iloc[0]
    ret, vol, sharpe = portfolio_performance(row[["A", "B", "C"]], MU, COV, 0.02)
    assert (row["return"], row["volatility"], row["sharpe"]) == pytest.approx((ret, vol, sharpe))


def test_simulate_portfolios_is_reproducible_from_the_seed():
    first = simulate_portfolios(MU, COV, 0.02, n=100, seed=3)
    again = simulate_portfolios(MU, COV, 0.02, n=100, seed=3)
    pd.testing.assert_frame_equal(first, again)


def test_best_simulated_picks_lowest_volatility_and_highest_sharpe():
    portfolios = pd.DataFrame(
        {"return": [0.05, 0.08, 0.12], "volatility": [0.10, 0.08, 0.20], "sharpe": [0.3, 0.5, 0.75]}
    )
    min_vol, max_sharpe = best_simulated(portfolios)
    assert min_vol.name == 1
    assert max_sharpe.name == 2
