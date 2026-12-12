import pandas as pd
import pytest

from markowitz.estimate import daily_returns, expected_returns


def test_daily_returns_are_simple_percentage_changes():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0], "B": [50.0, 50.0, 55.0]})
    returns = daily_returns(prices)
    assert returns["A"].tolist() == pytest.approx([0.10, -0.10])
    assert returns["B"].tolist() == pytest.approx([0.0, 0.10])


def test_expected_returns_annualise_the_mean_daily_return():
    returns = pd.DataFrame({"A": [0.001] * 10, "B": [0.002, 0.0] * 5})
    mu = expected_returns(returns)
    assert mu["A"] == pytest.approx(0.252)
    assert mu["B"] == pytest.approx(0.252)
