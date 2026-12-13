import numpy as np
import pandas as pd
import pytest

from markowitz.backtest import (
    STRATEGIES,
    portfolio_returns,
    rebalance_dates,
    sixty_forty,
    trailing_window,
    walk_forward_weights,
)


@pytest.fixture
def returns() -> pd.DataFrame:
    days = pd.bdate_range("2020-01-01", "2023-06-30", name="Date")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.normal(0.0004, 0.01, (len(days), 3)), index=days, columns=["SPY", "B", "TLT"]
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
    assert list(weights.columns) == ["SPY", "B", "TLT"]
    assert (weights >= -1e-12).all().all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)


def test_benchmark_strategies_hold_fixed_weights(returns, tbill):
    equal = walk_forward_weights(returns, tbill, STRATEGIES["equal weight"], lookback_years=2)
    spy = walk_forward_weights(returns, tbill, STRATEGIES["SPY only"], lookback_years=2)
    np.testing.assert_allclose(equal, 1 / 3)
    assert (spy["SPY"] == 1.0).all()
    assert (spy[["B", "TLT"]] == 0.0).all().all()


def test_sixty_forty_holds_spy_and_tlt():
    days = pd.bdate_range("2020-01-01", "2022-12-30", name="Date")
    returns = pd.DataFrame(0.0, index=days, columns=["SPY", "QQQ", "TLT"])
    tbill = pd.Series(2.0, index=days)
    weights = walk_forward_weights(returns, tbill, STRATEGIES["60/40"], lookback_years=2)
    assert (weights["SPY"] == 0.6).all() and (weights["TLT"] == 0.4).all()
    assert (weights["QQQ"] == 0.0).all()


def test_sixty_forty_needs_spy_and_tlt():
    with pytest.raises(ValueError, match="missing TLT"):
        sixty_forty(pd.Index(["SPY", "QQQ"]))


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


DAYS = pd.bdate_range("2024-01-01", periods=5, name="Date")


def test_single_asset_portfolio_earns_that_asset(returns):
    weights = pd.DataFrame({"SPY": 1.0, "B": 0.0, "TLT": 0.0}, index=returns.index[[100, 400]])
    daily, _ = portfolio_returns(returns, weights)
    assert daily.index[0] == returns.index[101]
    pd.testing.assert_series_equal(daily, returns.loc[daily.index, "SPY"], check_names=False)


def test_weights_drift_between_rebalances():
    # A gains 10% a day and B is flat. Bought 50/50, A grows to more than half the portfolio,
    # so day two returns more than day one.
    returns = pd.DataFrame({"A": 0.10, "B": 0.0}, index=DAYS[:3])
    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=DAYS[:1])
    daily, _ = portfolio_returns(returns, weights)
    assert daily.tolist() == pytest.approx([0.05, 1.105 / 1.05 - 1])


def test_each_rebalance_applies_from_the_next_day():
    returns = pd.DataFrame({"A": [0.0, 0.01, 0.02, 0.03, 0.04], "B": 0.0}, index=DAYS)
    weights = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=DAYS[[0, 2]])
    daily, _ = portfolio_returns(returns, weights)
    # Days 1 and 2 hold A (chosen on day 0); days 3 and 4 hold B (chosen on day 2).
    assert daily.tolist() == pytest.approx([0.01, 0.02, 0.0, 0.0])


def test_turnover_counts_trades_back_to_target():
    returns = pd.DataFrame({"A": 0.10, "B": 0.0}, index=DAYS[:4])
    weights = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=DAYS[[0, 1]])
    _, turnover = portfolio_returns(returns, weights)
    drifted_a = 0.55 / 1.05  # after A's 10% day
    assert turnover.tolist() == pytest.approx([1.0, 2 * (drifted_a - 0.5)])


def test_trading_costs_come_out_of_returns():
    returns = pd.DataFrame({"A": 0.0, "B": 0.0}, index=DAYS)
    weights = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=DAYS[[0, 2]])
    daily, turnover = portfolio_returns(returns, weights, cost_bps=10)
    assert turnover.tolist() == pytest.approx([1.0, 2.0])  # buy A; sell all of A, buy B
    assert daily.tolist() == pytest.approx([-0.001, 0.0, -0.002, 0.0])


def test_command_line_backtest_on_the_stored_data(capsys, tmp_path):
    from pathlib import Path

    from markowitz.backtest import main

    data = Path(__file__).resolve().parents[1] / "data"
    chart = tmp_path / "backtest.png"
    main(
        [
            "--prices", str(data / "prices.csv"),
            "--tbill", str(data / "tbill_3m.csv"),
            "--chart", str(chart),
        ]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert "Out of sample: 2019-02-01 to 2025-12-31 (1,739 trading days)" in out
    for row in ("max Sharpe", "min volatility", "equal weight", "SPY only", "60/40", "hindsight"):
        assert row in out
    assert "Sharpe 95% CI" in out and "SPY ahead" in out and "2022" in out
    assert chart.read_bytes()[:4] == b"\x89PNG"


@pytest.mark.parametrize(
    ("frequency", "first", "count"),
    [("W", "2022-01-07", 77), ("M", "2022-01-31", 17), ("Q", "2022-03-31", 5)],
)
def test_rebalance_dates_follow_the_frequency(returns, frequency, first, count):
    dates = rebalance_dates(returns, lookback_years=2, frequency=frequency)
    assert dates[0] == pd.Timestamp(first)
    assert len(dates) == count
    periods = dates.to_period(frequency)
    assert periods.is_unique  # one rebalance per period


def test_walk_forward_weights_follow_the_frequency(returns, tbill):
    weights = walk_forward_weights(
        returns, tbill, STRATEGIES["equal weight"], lookback_years=2, frequency="Q"
    )
    assert list(weights.index) == list(rebalance_dates(returns, 2, "Q"))
