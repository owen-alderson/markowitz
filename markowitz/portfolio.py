"""Return, volatility and Sharpe ratio of a portfolio."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def portfolio_performance(
    weights: ArrayLike, mu: ArrayLike, cov: ArrayLike, risk_free: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Annual expected return, volatility and Sharpe ratio for one or many portfolios.

    ``weights`` is one weight vector (n_assets,) or a stack of them (n_portfolios, n_assets).

    - return     = w . mu
    - volatility = sqrt(w' Cov w)
    - Sharpe     = (return - risk_free) / volatility
    """
    w = np.asarray(weights, dtype=float)
    ret = w @ np.asarray(mu, dtype=float)
    vol = np.sqrt(np.einsum("...i,ij,...j->...", w, np.asarray(cov, dtype=float), w))
    return ret, vol, (ret - risk_free) / vol
