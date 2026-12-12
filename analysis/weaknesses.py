"""Checks behind docs/lessons.md. Run from the repository root: python analysis/weaknesses.py"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from markowitz.backtest import (
    STRATEGIES,
    holding_periods,
    portfolio_returns,
    trailing_window,
    walk_forward_weights,
)
from markowitz.estimate import TRADING_DAYS, covariance_matrix, daily_returns, expected_returns
from markowitz.performance import daily_risk_free
from markowitz.portfolio import portfolio_performance
from markowitz.prices import PRICES_CSV, TBILL, TBILL_CSV, load_prices, risk_free_rate

LOOKBACK = 3
COST_BPS = 10


def sharpe(daily: pd.Series, tbill: pd.Series) -> float:
    excess = daily - daily_risk_free(tbill, daily.index)
    return excess.mean() / excess.std() * np.sqrt(TRADING_DAYS)


def block_bootstrap_sharpe_gap(
    excess: pd.DataFrame, block: int = 21, samples: int = 2_000, seed: int = 0
) -> np.ndarray:
    """Sharpe ratio of the first column minus the second, over resampled histories built from
    blocks of consecutive days (which keeps short-run patterns such as volatility clusters)."""
    rng = np.random.default_rng(seed)
    x, n = excess.to_numpy(), len(excess)
    gaps = np.empty(samples)
    for i in range(samples):
        starts = rng.integers(0, n - block, n // block + 1)
        sample = x[np.concatenate([np.arange(s, s + block) for s in starts])[:n]]
        ratios = sample.mean(axis=0) / sample.std(axis=0) * np.sqrt(TRADING_DAYS)
        gaps[i] = ratios[0] - ratios[1]
    return gaps


def convex_max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float) -> np.ndarray:
    """Long-only maximum Sharpe as a convex problem: minimise y'Cov y subject to
    (mu - rf)'y = 1, y >= 0, then rescale y to sum to 1. Any minimum found is the global one."""
    excess = mu - rf
    result = minimize(
        lambda y: y @ cov @ y,
        np.full(len(mu), 1 / len(mu)),
        method="SLSQP",
        bounds=[(0, None)] * len(mu),
        constraints=[{"type": "eq", "fun": lambda y: excess @ y - 1}],
        options={"ftol": 1e-14, "maxiter": 1_000},
    )
    return result.x / result.x.sum()


def main() -> None:
    prices = load_prices(PRICES_CSV)
    returns = daily_returns(prices)
    tbill = load_prices(TBILL_CSV)[TBILL]
    weights = {
        name: walk_forward_weights(returns, tbill, strategy, LOOKBACK)
        for name, strategy in STRATEGIES.items()
    }
    daily = pd.DataFrame(
        {name: portfolio_returns(returns, w, COST_BPS)[0] for name, w in weights.items()}
    )
    years = len(daily) / TRADING_DAYS
    ratios = daily.apply(sharpe, tbill=tbill)

    print("1. Is the edge over SPY significant?")
    for name, ratio in ratios.items():
        error = np.sqrt((1 + ratio**2 / 2) / years)  # Lo (2002), assuming independent returns
        print(f"   {name:15} Sharpe {ratio:.2f} +/- {error:.2f}")
    excess = daily.sub(daily_risk_free(tbill, daily.index), axis=0)
    gaps = block_bootstrap_sharpe_gap(excess[["max Sharpe", "SPY only"]])
    low, high = np.percentile(gaps, [2.5, 97.5])
    print(
        f"   max Sharpe minus SPY: {ratios['max Sharpe'] - ratios['SPY only']:.2f}, "
        f"95% bootstrap interval {low:.2f} to {high:.2f}, "
        f"no edge in {np.mean(gaps <= 0):.0%} of samples"
    )

    print("\n2. How noisy are 3-year expected returns?")
    window = trailing_window(returns, returns.index[-1], LOOKBACK)
    error = window.std() * np.sqrt(TRADING_DAYS) / np.sqrt(LOOKBACK)
    print("   standard error of each annual mean, percentage points:")
    print("   " + ", ".join(f"{t} {e:.1%}" for t, e in error.items()))

    print(
        "\n3. How much does the lookback matter? "
        "(Sharpe over 2021-2025, which every lookback covers)"
    )
    for lookback in range(1, 6):
        w = walk_forward_weights(returns, tbill, STRATEGIES["max Sharpe"], lookback)
        result = portfolio_returns(returns, w, COST_BPS)[0].loc["2021":]
        print(f"   max Sharpe, {lookback}-year lookback: {sharpe(result, tbill):.2f}")

    print("\n4. A fairer benchmark")
    sixty_forty = pd.DataFrame(0.0, index=weights["SPY only"].index, columns=returns.columns)
    sixty_forty[["SPY", "TLT"]] = [0.6, 0.4]
    result = portfolio_returns(returns, sixty_forty, COST_BPS)[0]
    print(f"   60/40 SPY/TLT, rebalanced monthly: Sharpe {sharpe(result, tbill):.2f}")

    print("\n5. Is the risk forecast right?")
    min_vol = weights["min volatility"]
    forecast = pd.Series(
        {
            d: np.sqrt(
                min_vol.loc[d]
                @ covariance_matrix(trailing_window(returns, d, LOOKBACK))
                @ min_vol.loc[d]
            )
            for d in min_vol.index
        }
    )
    held = holding_periods(returns, min_vol).loc[daily.index]
    realised = daily["min volatility"].groupby(held).std() * np.sqrt(TRADING_DAYS)
    print(
        f"   min volatility, average month: forecast {forecast.mean():.1%}, "
        f"realised {realised.mean():.1%}"
    )
    year_2022 = daily["min volatility"].loc["2022"].std() * np.sqrt(TRADING_DAYS)
    print(
        f"   2022: forecast {forecast.loc['2021-12':'2022-11'].mean():.1%}, "
        f"realised {year_2022:.1%}"
    )

    print("\n6. Does the return horizon change correlations? (with SPY, 2016-2025)")
    weekly = prices.resample("W-FRI").last().pct_change().dropna()
    for ticker in ("GLD", "TLT", "EEM", "EFA"):
        daily_corr = returns[ticker].corr(returns["SPY"])
        weekly_corr = weekly[ticker].corr(weekly["SPY"])
        print(f"   {ticker}: daily {daily_corr:.2f}, weekly {weekly_corr:.2f}")

    print("\n7. Trading at the next day's close instead of the same close")
    for name in ("max Sharpe", "min volatility"):
        w = weights[name]
        delayed = w.set_axis([returns.index[returns.index.get_loc(d) + 1] for d in w.index])
        result = portfolio_returns(returns, delayed, COST_BPS)[0]
        print(f"   {name}: Sharpe {ratios[name]:.3f} -> {sharpe(result, tbill):.3f}")

    print("\n8. Does the optimizer find the true maximum Sharpe?")
    worst, all_negative = 0.0, 0
    for d, w in weights["max Sharpe"].iterrows():
        window = trailing_window(returns, d, LOOKBACK)
        mu, cov = expected_returns(window).to_numpy(), covariance_matrix(window).to_numpy()
        rf = risk_free_rate(tbill.loc[window.index[0] : d])
        if (mu <= rf).all():
            all_negative += 1
            continue
        best = portfolio_performance(convex_max_sharpe(mu, cov, rf), mu, cov, rf)[2]
        found = portfolio_performance(w.to_numpy(), mu, cov, rf)[2]
        worst = max(worst, best - found)
    print(
        f"   {len(weights['max Sharpe'])} windows; largest Sharpe shortfall against the convex "
        f"solution {worst:.5f}; windows where no asset beat cash: {all_negative}"
    )


if __name__ == "__main__":
    main()
