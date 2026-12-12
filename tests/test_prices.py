import sys
import types

import numpy as np
import pandas as pd
import pytest

from markowitz.prices import download_prices, load_prices, risk_free_rate, save_prices


def fake_yfinance(closes: pd.DataFrame) -> types.ModuleType:
    """A stand-in for yfinance whose download() returns the given closes."""
    module = types.ModuleType("yfinance")

    def download(tickers, start, end, auto_adjust, progress):
        assert auto_adjust is True
        return pd.concat({"Close": closes}, axis=1)  # (field, ticker) columns like yfinance

    module.download = download
    return module


@pytest.fixture
def closes() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=4, freq="B", name="Date")
    return pd.DataFrame(
        {"BBB": [10.0, 11.0, np.nan, 12.0], "AAA": [100.0, 101.0, 102.0, 103.0]},
        index=dates,
    )


def test_download_orders_columns_and_drops_incomplete_days(monkeypatch, closes):
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance(closes))
    prices = download_prices(["AAA", "BBB"], "2024-01-01", "2024-02-01")
    assert list(prices.columns) == ["AAA", "BBB"]
    assert len(prices) == 3
    assert not prices.isna().any().any()


def test_download_rejects_ticker_without_data(monkeypatch, closes):
    closes["CCC"] = np.nan
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance(closes))
    with pytest.raises(ValueError, match="CCC"):
        download_prices(["AAA", "CCC"], "2024-01-01", "2024-02-01")


def test_save_and_load_round_trip(tmp_path, closes):
    prices = closes.dropna()
    path = tmp_path / "prices.csv"
    save_prices(prices, path)
    loaded = load_prices(path)
    pd.testing.assert_frame_equal(loaded, prices, check_freq=False)


def test_risk_free_rate_is_mean_yield_as_a_decimal():
    assert risk_free_rate(pd.Series([2.0, 4.0, 3.0])) == pytest.approx(0.03)
