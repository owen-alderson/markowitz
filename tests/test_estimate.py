import pandas as pd
import pytest

from markowitz.estimate import daily_returns


def test_daily_returns_are_simple_percentage_changes():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0], "B": [50.0, 50.0, 55.0]})
    returns = daily_returns(prices)
    assert returns["A"].tolist() == pytest.approx([0.10, -0.10])
    assert returns["B"].tolist() == pytest.approx([0.0, 0.10])
