import numpy as np
import pandas as pd
import pytest

from markowitz.backtest import rebalance_dates, trailing_window


@pytest.fixture
def returns() -> pd.DataFrame:
    days = pd.bdate_range("2020-01-01", "2023-06-30", name="Date")
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0.0004, 0.01, (len(days), 3)), index=days, columns=list("ABC"))


def test_rebalance_dates_are_month_ends_after_the_lookback(returns):
    dates = rebalance_dates(returns, lookback_years=2)
    assert dates[0] == pd.Timestamp("2022-01-31")
    assert dates[-1] == pd.Timestamp("2023-05-31")  # 2023-06-30 is the last day: nothing follows
    assert len(dates) == 17
    for date in dates:
        assert date == returns.loc[returns.index.to_period("M") == date.to_period("M")].index[-1]


def test_trailing_window_never_looks_ahead(returns):
    date = pd.Timestamp("2022-06-30")
    window = trailing_window(returns, date, years=2)
    assert window.index[-1] == date
    assert window.index[0] > date - pd.DateOffset(years=2)
    assert window.index[0] <= date - pd.DateOffset(years=2) + pd.Timedelta(days=3)
