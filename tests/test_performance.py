import numpy as np
import pandas as pd
import pytest

from markowitz.performance import (
    bootstrap_sharpe,
    calendar_year_returns,
    daily_risk_free,
    deflated_sharpe,
    drawdowns,
    expected_max_sharpe,
    intervals,
    probabilistic_sharpe,
    summary,
)


def frame(values, start="2024-01-01"):
    days = pd.bdate_range(start, periods=len(values))
    return pd.DataFrame({"S": values}, index=days)


def test_daily_risk_free_spreads_the_annual_yield_over_trading_days():
    days = pd.bdate_range("2024-01-01", periods=3)
    tbill = pd.Series([2.52, 5.04], index=days[[0, 2]])
    assert daily_risk_free(tbill, days).tolist() == pytest.approx([0.0001, 0.0001, 0.0002])


def test_drawdowns_measure_the_fall_from_the_last_peak():
    daily = frame([0.10, -0.10, 0.25])  # wealth 1.10, 0.99, 1.2375
    assert drawdowns(daily)["S"].tolist() == pytest.approx([0.0, -0.10, 0.0])


def test_drawdowns_count_a_loss_from_the_starting_dollar():
    daily = frame([-0.20, 0.10])
    assert drawdowns(daily)["S"].tolist() == pytest.approx([-0.20, -0.12])


def test_summary_annualises_growth_volatility_and_sharpe():
    rng = np.random.default_rng(0)
    daily = frame(rng.normal(0.0005, 0.01, 504))
    rf = pd.Series(0.0001, index=daily.index)
    row = summary(daily, rf).loc["S"]
    excess = daily["S"] - 0.0001
    assert row["CAGR"] == pytest.approx((1 + daily["S"]).prod() ** 0.5 - 1)
    assert row["volatility"] == pytest.approx(daily["S"].std() * np.sqrt(252))
    assert row["Sharpe"] == pytest.approx(excess.mean() / excess.std() * np.sqrt(252))
    assert row["max drawdown"] == pytest.approx(drawdowns(daily)["S"].min())


def test_calendar_year_returns_compound_within_each_year():
    daily = frame([0.10, 0.10, -0.50], start="2024-12-30")  # Mon 30th, Tue 31st, Wed Jan 1st
    years = calendar_year_returns(daily)["S"]
    assert years.to_dict() == pytest.approx({2024: 0.21, 2025: -0.50})


def test_bootstrap_sharpe_is_reproducible_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    excess = frame(rng.normal(0.0004, 0.01, 1_000)).assign(T=rng.normal(0.0, 0.01, 1_000))
    first = bootstrap_sharpe(excess, samples=500, seed=3)
    pd.testing.assert_frame_equal(first, bootstrap_sharpe(excess, samples=500, seed=3))
    assert first.shape == (500, 2) and list(first.columns) == ["S", "T"]
    estimate = excess.mean() / excess.std() * np.sqrt(252)
    ranges = intervals(first)
    assert (ranges["low"] < estimate).all() and (estimate < ranges["high"]).all()


def test_bootstrap_resamples_every_strategy_on_the_same_days():
    rng = np.random.default_rng(2)
    values = rng.normal(0.0003, 0.01, 800)
    excess = frame(values).assign(T=values)  # two identical strategies
    resampled = bootstrap_sharpe(excess, samples=200)
    assert (resampled["S"] - resampled["T"]).abs().max() == 0.0


def test_bootstrap_interval_narrows_with_more_history():
    rng = np.random.default_rng(4)
    long = frame(rng.normal(0.0004, 0.01, 2_520))
    short = long.iloc[:504]

    def width(excess):
        ranges = intervals(bootstrap_sharpe(excess, samples=500))
        return (ranges["high"] - ranges["low"]).iloc[0]

    assert width(long) < width(short)


def test_intervals_give_the_central_range():
    resampled = pd.DataFrame({"S": np.arange(1, 1001, dtype=float)})
    ranges = intervals(resampled, level=0.9)
    assert ranges.loc["S", "low"] == pytest.approx(50.95)
    assert ranges.loc["S", "high"] == pytest.approx(950.05)


def test_deflated_sharpe_matches_the_paper_example():
    # Bailey & Lopez de Prado (2014): 100 trials whose annual Sharpe ratios have variance 0.5,
    # the best with an annual Sharpe of 2.5 over 5 years of 250 days, skew -3, kurtosis 10.
    sr0 = expected_max_sharpe(0.5 / 250, 100)
    assert sr0 == pytest.approx(0.1132, abs=5e-5)
    assert probabilistic_sharpe(2.5 / np.sqrt(250), sr0, 1250, -3, 10) == pytest.approx(
        0.9004, abs=5e-4
    )


def test_more_trials_raise_the_bar():
    bars = [expected_max_sharpe(0.001, n) for n in (2, 10, 100, 1000)]
    assert bars == sorted(bars)


def test_probabilistic_sharpe_is_one_half_at_the_benchmark():
    assert probabilistic_sharpe(0.05, 0.05, 500, 0.0, 3.0) == pytest.approx(0.5)


def test_deflated_sharpe_falls_as_trials_rise():
    rng = np.random.default_rng(5)
    excess = pd.Series(rng.normal(0.0005, 0.01, 1_500))
    values = [deflated_sharpe(excess, 1 / 1_499, n) for n in (2, 20, 200)]
    assert values[0] > values[1] > values[2]
