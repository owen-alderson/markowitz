import numpy as np
import pandas as pd
import pytest

from markowitz.sensitivity import grid_returns, grid_summary, sharpe_grid


@pytest.fixture
def market():
    days = pd.bdate_range("2019-01-01", "2023-12-29", name="Date")
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(
        rng.normal(0.0004, 0.01, (len(days), 3)), index=days, columns=["SPY", "QQQ", "TLT"]
    )
    return returns, pd.Series(2.0, index=days)


def test_every_configuration_is_scored_over_the_same_dates(market):
    returns, tbill = market
    daily, turnover = grid_returns(
        returns, tbill, ["equal weight", "max Sharpe"], [1, 2], ["M", "Q"], cost_bps=10
    )
    assert daily.shape[1] == 8
    assert daily.columns.names == ["strategy", "lookback", "frequency"]
    assert not daily.isna().any().any()
    # The 2-year lookback's first returns come after its first rebalance at the end of Mar 2021.
    assert daily.index[0] == pd.Timestamp("2021-04-01")
    assert (turnover.dropna(how="all").index >= daily.index[0]).all()


def test_grid_summary_and_pivot(market):
    returns, tbill = market
    daily, turnover = grid_returns(returns, tbill, ["equal weight"], [1, 2], ["M", "Q"], 0)
    summary = grid_summary(daily, turnover, tbill)
    assert list(summary.columns) == [
        "strategy",
        "lookback",
        "frequency",
        "Sharpe",
        "CAGR",
        "turnover",
    ]
    assert len(summary) == 4
    grid = sharpe_grid(summary, "equal weight")
    assert list(grid.index) == [1, 2]
    assert list(grid.columns) == ["monthly", "quarterly"]
    one = summary.query("lookback == 2 and frequency == 'quarterly'")["Sharpe"].item()
    assert grid.loc[2, "quarterly"] == pytest.approx(one)
    # Equal weight holds the same weights whatever the lookback, so only the frequency matters.
    assert grid.loc[1, "monthly"] == pytest.approx(grid.loc[2, "monthly"])
