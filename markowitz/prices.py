"""Download and store daily price history."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

# Eight ETFs spanning US and international stocks, bonds, gold and real estate.
TICKERS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ")
START = "2016-01-01"
END = "2026-01-01"  # exclusive, so the data ends on the last trading day of 2025
TBILL = "^IRX"  # 13-week US Treasury bill yield, in percent

DATA_DIR = Path("data")
PRICES_CSV = DATA_DIR / "prices.csv"
TBILL_CSV = DATA_DIR / "tbill_3m.csv"


def download_prices(tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """Daily closing prices adjusted for splits and dividends, one column per ticker.

    ``end`` is exclusive. Days on which any ticker has no price are dropped, so every
    column covers the same dates.
    """
    import yfinance as yf  # only needed to refresh the data, so imported here

    data = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)
    closes = data["Close"]
    missing = [t for t in tickers if t not in closes.columns or closes[t].isna().all()]
    if missing:
        raise ValueError(f"no price data for: {', '.join(missing)}")
    return closes[list(tickers)].dropna()


def save_prices(prices: pd.DataFrame, path: str | Path) -> None:
    prices.to_csv(path, index_label="Date", float_format="%.6f")


def load_prices(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def risk_free_rate(tbill_yield: pd.Series) -> float:
    """Average annual risk-free rate from 3-month T-bill yields quoted in percent (^IRX)."""
    return float(tbill_yield.mean()) / 100


def main() -> None:
    """Refresh the stored price and T-bill data: ``python -m markowitz.prices``."""
    DATA_DIR.mkdir(exist_ok=True)
    prices = download_prices(TICKERS, START, END)
    save_prices(prices, PRICES_CSV)
    save_prices(download_prices([TBILL], START, END), TBILL_CSV)
    print(f"{len(prices)} days, {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")


if __name__ == "__main__":
    main()
