import numpy as np
import pytest

from markowitz.portfolio import portfolio_performance

MU = np.array([0.10, 0.05])
COV = np.array([[0.04, 0.0], [0.0, 0.04]])  # two uncorrelated assets, 20% volatility each


def test_single_asset_portfolio_matches_the_asset():
    ret, vol, sharpe = portfolio_performance([1.0, 0.0], MU, COV, risk_free=0.02)
    assert ret == pytest.approx(0.10)
    assert vol == pytest.approx(0.20)
    assert sharpe == pytest.approx((0.10 - 0.02) / 0.20)


def test_diversifying_uncorrelated_assets_lowers_volatility():
    ret, vol, _ = portfolio_performance([0.5, 0.5], MU, COV)
    assert ret == pytest.approx(0.075)
    assert vol == pytest.approx(0.20 / np.sqrt(2))


def test_stacked_weights_match_one_at_a_time():
    weights = np.array([[1.0, 0.0], [0.5, 0.5], [0.2, 0.8]])
    stacked = portfolio_performance(weights, MU, COV, risk_free=0.01)
    for i, w in enumerate(weights):
        single = portfolio_performance(w, MU, COV, risk_free=0.01)
        for got, want in zip(stacked, single, strict=True):
            assert got[i] == pytest.approx(want)
