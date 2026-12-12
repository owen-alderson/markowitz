"""Solve for optimal long-only portfolios."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _solve(
    objective: Callable[[np.ndarray], float], n_assets: int, constraints: list[dict] | None = None
) -> np.ndarray:
    """Minimise ``objective`` over long-only weights that sum to 1."""
    result = minimize(
        objective,
        x0=np.full(n_assets, 1 / n_assets),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}, *(constraints or [])],
        options={"ftol": 1e-12, "maxiter": 1_000},
    )
    if not result.success:
        raise RuntimeError(f"optimizer did not converge: {result.message}")
    weights = np.clip(result.x, 0.0, None)  # remove tiny negatives left by the solver
    return weights / weights.sum()


def min_volatility(cov: pd.DataFrame) -> pd.Series:
    """Weights of the long-only portfolio with the lowest volatility."""
    sigma = cov.to_numpy()
    weights = _solve(lambda w: w @ sigma @ w, len(cov))
    return pd.Series(weights, index=cov.index)


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, risk_free: float) -> pd.Series:
    """Weights of the long-only portfolio with the highest Sharpe ratio (the tangency portfolio)."""
    m, sigma = mu.to_numpy(), cov.to_numpy()
    weights = _solve(lambda w: -(w @ m - risk_free) / np.sqrt(w @ sigma @ w), len(mu))
    return pd.Series(weights, index=mu.index)
