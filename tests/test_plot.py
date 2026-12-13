import numpy as np
import pandas as pd
import pytest

from markowitz.optimize import efficient_frontier
from markowitz.plot import plot_backtest, plot_frontier, plot_sensitivity
from markowitz.simulate import simulate_portfolios

MU = pd.Series({"A": 0.10, "B": 0.07, "C": 0.05})
COV = pd.DataFrame(
    [[0.040, 0.006, 0.002], [0.006, 0.0225, 0.003], [0.002, 0.003, 0.010]],
    index=MU.index,
    columns=MU.index,
)


@pytest.fixture
def chart_inputs():
    return simulate_portfolios(MU, COV, 0.02, n=300), efficient_frontier(MU, COV, points=10)


ASSETS = pd.DataFrame({"return": MU, "volatility": np.sqrt(np.diag(COV))})


def draw(simulated, frontier):
    return plot_frontier(
        simulated,
        frontier,
        ASSETS,
        min_vol=(0.09, 0.06),
        max_sharpe=(0.12, 0.075),
        risk_free=0.02,
    )


def test_plot_frontier_draws_cloud_and_frontier(chart_inputs):
    simulated, frontier = chart_inputs
    ax = draw(simulated, frontier).axes[0]
    assert len(ax.collections[0].get_offsets()) == 300
    line = ax.get_lines()[0]
    np.testing.assert_allclose(line.get_xdata(), frontier["volatility"])
    assert ax.get_xlabel() == "Annual volatility"


def test_plot_frontier_saves_a_png(tmp_path, chart_inputs):
    path = tmp_path / "frontier.png"
    draw(*chart_inputs).savefig(path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_frontier_marks_optimal_portfolios_and_capital_market_line(chart_inputs):
    ax = draw(*chart_inputs).axes[0]
    labels = ax.get_legend_handles_labels()[1]
    assert {"Minimum volatility", "Maximum Sharpe", "Capital market line"} <= set(labels)
    cml = next(line for line in ax.get_lines() if line.get_label() == "Capital market line")
    x, y = cml.get_xdata(), cml.get_ydata()
    assert (x[0], y[0]) == (0.0, 0.02)  # starts at the risk-free rate
    slope = (y[1] - y[0]) / (x[1] - x[0])
    assert slope == pytest.approx((0.075 - 0.02) / 0.12)  # the max-Sharpe portfolio's Sharpe


def test_plot_frontier_labels_each_asset(chart_inputs):
    ax = draw(*chart_inputs).axes[0]
    assert [text.get_text() for text in ax.texts] == ["A", "B", "C"]


def test_plot_backtest_draws_growth_drawdowns_and_weights(tmp_path):
    days = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(0)
    daily = pd.DataFrame(rng.normal(0.0005, 0.01, (60, 2)), index=days, columns=["one", "two"])
    weights = pd.DataFrame({"A": [0.7, 0.2], "B": [0.3, 0.8]}, index=days[[0, 30]])
    fig = plot_backtest(daily, weights, "one")
    growth_ax, drawdown_ax, weights_ax = fig.axes
    assert [line.get_label() for line in growth_ax.get_lines()] == ["one", "two"]
    np.testing.assert_allclose(growth_ax.get_lines()[0].get_ydata(), (1 + daily["one"]).cumprod())
    assert len(drawdown_ax.get_lines()) == 2
    assert weights_ax.get_ylabel() == "one weights"
    fig.savefig(tmp_path / "backtest.png")


def test_plot_sensitivity_draws_one_labelled_heatmap_per_strategy(tmp_path):
    grid = pd.DataFrame(
        [[0.5, 0.6], [0.7, 0.8]],
        index=pd.Index([1, 2], name="lookback"),
        columns=["monthly", "quarterly"],
    )
    fig = plot_sensitivity({"max Sharpe": grid, "min volatility": grid - 0.2})
    first, second, _colorbar = fig.axes
    assert first.get_title() == "max Sharpe" and second.get_title() == "min volatility"
    assert [t.get_text() for t in first.texts] == ["0.50", "0.60", "0.70", "0.80"]
    assert [t.get_text() for t in first.get_yticklabels()] == ["1y", "2y"]
    fig.savefig(tmp_path / "sensitivity.png")
