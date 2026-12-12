from pathlib import Path

from markowitz.__main__ import main

DATA = Path(__file__).resolve().parents[1] / "data"
PATHS = ["--prices", str(DATA / "prices.csv"), "--tbill", str(DATA / "tbill_3m.csv")]


def test_cli_reports_assets_and_optimal_portfolios(capsys):
    main([*PATHS, "--portfolios", "500"])
    out = capsys.readouterr().out
    assert "8 assets, 2,514 trading days (2016-01-04 to 2025-12-31)" in out
    assert "risk-free rate 2.16%" in out
    for row in ("min vol (solved)", "max Sharpe (simulated)", "SPY", "GLD"):
        assert row in out


def test_cli_risk_free_override(capsys):
    main([*PATHS, "--portfolios", "100", "--risk-free", "0.05"])
    assert "risk-free rate 5.00%" in capsys.readouterr().out
