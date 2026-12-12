import numpy as np
import pandas as pd
import pytest

from markowitz.optimize import efficient_frontier
from markowitz.plot import plot_frontier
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


def test_plot_frontier_draws_cloud_and_frontier(chart_inputs):
    simulated, frontier = chart_inputs
    ax = plot_frontier(simulated, frontier).axes[0]
    assert len(ax.collections[0].get_offsets()) == 300
    line = ax.get_lines()[0]
    np.testing.assert_allclose(line.get_xdata(), frontier["volatility"])
    assert ax.get_xlabel() == "Annual volatility"


def test_plot_frontier_saves_a_png(tmp_path, chart_inputs):
    path = tmp_path / "frontier.png"
    plot_frontier(*chart_inputs).savefig(path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
