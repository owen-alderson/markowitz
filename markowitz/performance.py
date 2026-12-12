"""Performance statistics for daily return series, one column per strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from markowitz.estimate import TRADING_DAYS


def daily_risk_free(tbill_yield: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """The T-bill yield (annual, in percent) as a daily rate on each day of ``index``."""
    return (tbill_yield / 100 / TRADING_DAYS).reindex(index, method="ffill")


def drawdowns(daily: pd.DataFrame) -> pd.DataFrame:
    """How far each strategy is below its previous peak, from the $1 it started with."""
    wealth = (1 + daily).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1


def summary(daily: pd.DataFrame, rf_daily: pd.Series) -> pd.DataFrame:
    """Compound annual growth, volatility, Sharpe ratio and worst drawdown of each strategy."""
    wealth = (1 + daily).cumprod()
    years = len(daily) / TRADING_DAYS
    excess = daily.sub(rf_daily, axis=0)
    return pd.DataFrame(
        {
            "CAGR": wealth.iloc[-1] ** (1 / years) - 1,
            "volatility": daily.std() * np.sqrt(TRADING_DAYS),
            "Sharpe": excess.mean() / excess.std() * np.sqrt(TRADING_DAYS),
            "max drawdown": drawdowns(daily).min(),
        }
    )


def calendar_year_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """Each strategy's compound return in each calendar year."""
    return (1 + daily).groupby(daily.index.year.rename("year")).prod() - 1
