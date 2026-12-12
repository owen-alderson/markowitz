from pathlib import Path

from markowitz.__main__ import main

DATA = Path(__file__).resolve().parents[1] / "data"
PATHS = ["--prices", str(DATA / "prices.csv"), "--tbill", str(DATA / "tbill_3m.csv")]


def test_cli_reports_assets_and_optimal_portfolios(capsys, tmp_path):
    chart = tmp_path / "out" / "frontier.png"
    main([*PATHS, "--portfolios", "500", "--points", "10", "--chart", str(chart)])
    out = capsys.readouterr().out
    assert "8 assets, 2,514 trading days (2016-01-04 to 2025-12-31)" in out
    assert "risk-free rate 2.16%" in out
    for row in ("min vol (solved)", "max Sharpe (simulated)", "SPY", "GLD"):
        assert row in out
    assert chart.read_bytes()[:4] == b"\x89PNG"


def test_cli_risk_free_override(capsys, tmp_path):
    chart = tmp_path / "frontier.png"
    main(
        [
            *PATHS,
            "--portfolios",
            "100",
            "--points",
            "5",
            "--risk-free",
            "0.05",
            "--chart",
            str(chart),
        ]
    )
    assert "risk-free rate 5.00%" in capsys.readouterr().out
