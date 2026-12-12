import numpy as np
import pandas as pd
import pytest

from markowitz.performance import calendar_year_returns, daily_risk_free, drawdowns, summary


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
