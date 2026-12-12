import numpy as np

from markowitz.simulate import random_weights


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
