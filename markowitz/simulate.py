"""Simulate random long-only portfolios."""

from __future__ import annotations

import numpy as np


def random_weights(n_portfolios: int, n_assets: int, rng: np.random.Generator) -> np.ndarray:
    """Random long-only weights, each row summing to 1.

    Drawn from a flat Dirichlet distribution, which is uniform over every possible
    weighting. Normalising independent uniform draws (w / w.sum()) would not be: it
    crowds portfolios toward equal weights and rarely produces concentrated ones.
    """
    return rng.dirichlet(np.ones(n_assets), size=n_portfolios)
