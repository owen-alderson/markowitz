import numpy as np
import pandas as pd
import pytest

from markowitz.optimize import efficient_frontier, max_sharpe, min_volatility


def two_assets(vol_a: float, vol_b: float, corr: float) -> pd.DataFrame:
    cov_ab = corr * vol_a * vol_b
    return pd.DataFrame(
        [[vol_a**2, cov_ab], [cov_ab, vol_b**2]], index=["A", "B"], columns=["A", "B"]
    )


def test_min_volatility_matches_the_two_asset_formula():
    cov = two_assets(0.20, 0.30, corr=0.2)
    var_a, var_b, cov_ab = cov.loc["A", "A"], cov.loc["B", "B"], cov.loc["A", "B"]
    weight_a = (var_b - cov_ab) / (var_a + var_b - 2 * cov_ab)
    weights = min_volatility(cov)
    assert weights["A"] == pytest.approx(weight_a, abs=1e-6)
    assert weights.sum() == pytest.approx(1.0)


def test_min_volatility_weights_uncorrelated_assets_by_inverse_variance():
    variances = np.array([0.04, 0.01, 0.02])
    cov = pd.DataFrame(np.diag(variances), index=list("ABC"), columns=list("ABC"))
    expected = (1 / variances) / (1 / variances).sum()
    np.testing.assert_allclose(min_volatility(cov), expected, atol=1e-6)


def test_min_volatility_never_shorts():
    # Strongly correlated, so the unconstrained answer would short the riskier asset.
    cov = two_assets(0.10, 0.30, corr=0.9)
    weights = min_volatility(cov)
    assert (weights >= 0).all()
    assert weights["A"] == pytest.approx(1.0, abs=1e-6)


MU = pd.Series({"A": 0.10, "B": 0.07, "C": 0.05})
COV = pd.DataFrame(
    [[0.040, 0.006, 0.002], [0.006, 0.0225, 0.003], [0.002, 0.003, 0.010]],
    index=MU.index,
    columns=MU.index,
)


def test_max_sharpe_matches_the_tangency_formula():
    # Without the long-only limit the tangency portfolio is proportional to
    # inverse(Cov) @ (mu - rf). These inputs give all-positive weights, so it applies.
    raw = np.linalg.solve(COV, MU - 0.02)
    expected = raw / raw.sum()
    assert (expected > 0).all()
    np.testing.assert_allclose(max_sharpe(MU, COV, risk_free=0.02), expected, atol=1e-4)


def test_max_sharpe_drops_an_asset_that_only_adds_risk():
    mu = pd.Series({"A": 0.10, "B": 0.01})
    cov = two_assets(0.20, 0.20, corr=0.8)
    weights = max_sharpe(mu, cov, risk_free=0.02)
    assert weights["B"] == pytest.approx(0.0, abs=1e-6)


def test_efficient_frontier_runs_from_min_volatility_to_the_best_asset():
    frontier = efficient_frontier(MU, COV, points=20)
    min_vol_weights = min_volatility(COV)
    assert len(frontier) == 20
    assert frontier["return"].iloc[0] == pytest.approx(min_vol_weights @ MU, abs=1e-6)
    assert frontier["return"].iloc[-1] == pytest.approx(MU.max(), abs=1e-6)
    assert frontier["volatility"].iloc[-1] == pytest.approx(np.sqrt(COV.loc["A", "A"]), abs=1e-6)


def test_efficient_frontier_trades_more_risk_for_more_return():
    frontier = efficient_frontier(MU, COV, points=20)
    assert frontier["return"].is_monotonic_increasing
    assert (np.diff(frontier["volatility"]) > -1e-9).all()
