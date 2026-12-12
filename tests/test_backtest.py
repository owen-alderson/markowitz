import numpy as np
import pandas as pd
import pytest

from markowitz.backtest import STRATEGIES, rebalance_dates, trailing_window, walk_forward_weights


@pytest.fixture
def returns() -> pd.DataFrame:
    days = pd.bdate_range("2020-01-01", "2023-06-30", name="Date")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.normal(0.0004, 0.01, (len(days), 3)), index=days, columns=["SPY", "B", "C"]
    )


@pytest.fixture
def tbill(returns) -> pd.Series:
    return pd.Series(2.0, index=returns.index)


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


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_every_strategy_is_long_only_and_fully_invested(returns, tbill, name):
    weights = walk_forward_weights(returns, tbill, STRATEGIES[name], lookback_years=2)
    assert list(weights.index) == list(rebalance_dates(returns, 2))
    assert list(weights.columns) == ["SPY", "B", "C"]
    assert (weights >= -1e-12).all().all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)


def test_benchmark_strategies_hold_fixed_weights(returns, tbill):
    equal = walk_forward_weights(returns, tbill, STRATEGIES["equal weight"], lookback_years=2)
    spy = walk_forward_weights(returns, tbill, STRATEGIES["SPY only"], lookback_years=2)
    np.testing.assert_allclose(equal, 1 / 3)
    assert (spy["SPY"] == 1.0).all()
    assert (spy[["B", "C"]] == 0.0).all().all()


def test_weights_do_not_depend_on_future_returns(returns, tbill):
    cutoff = pd.Timestamp("2022-09-30")
    changed = returns.copy()
    changed.loc[changed.index > cutoff] *= -5  # rewrite everything after the cutoff
    strategy = STRATEGIES["max Sharpe"]
    original = walk_forward_weights(returns, tbill, strategy, lookback_years=2)
    rewritten = walk_forward_weights(changed, tbill, strategy, lookback_years=2)
    before = original.index <= cutoff
    pd.testing.assert_frame_equal(original[before], rewritten[before])
    assert not np.allclose(original[~before], rewritten[~before])
