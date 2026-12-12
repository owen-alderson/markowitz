# markowitz

A Markowitz mean-variance portfolio optimizer. It estimates each asset's expected return and the covariance matrix from ten years of daily prices, simulates thousands of random portfolios, traces the efficient frontier, and solves for the minimum-volatility and maximum-Sharpe portfolios.

![Random portfolios, the efficient frontier and the optimal portfolios](docs/frontier.png)

## The universe

Eight ETFs that cover the main asset classes, with daily prices from 2016-01-04 to 2025-12-31 (2,514 trading days):

| Ticker | What it holds |
|---|---|
| SPY | US large-cap stocks (S&P 500) |
| QQQ | US large-cap tech (Nasdaq-100) |
| IWM | US small-cap stocks (Russell 2000) |
| EFA | Developed markets outside North America |
| EEM | Emerging-market stocks |
| TLT | Long-term US Treasury bonds (20+ years) |
| GLD | Gold |
| VNQ | US real estate (REITs) |

The risk-free rate is the average 3-month US Treasury bill yield over the same period: 2.16%.

## Method

1. **Returns.** Simple daily returns from prices adjusted for splits and dividends: `r_t = P_t / P_{t-1} - 1`.
2. **Expected returns.** The mean daily return times 252 trading days. This is the arithmetic mean, the input mean-variance optimization uses. It is higher than the compound growth rate, and the gap grows with volatility.
3. **Covariance matrix.** The sample covariance of daily returns times 252. Treating days as independent makes variance grow linearly with time, so volatility grows with the square root of time.
4. **Portfolio maths.** For weights `w`: return `w · μ`, volatility `√(wᵀ Σ w)`, and Sharpe ratio `(return − risk-free) / volatility`.
5. **Random portfolios.** 10,000 long-only weightings drawn from a flat Dirichlet distribution, which is uniform over every way of splitting 100% across the eight assets. The common shortcut of normalising independent uniform draws is not uniform: it crowds portfolios toward equal weights.
6. **Optimization.** SLSQP (`scipy.optimize`) over long-only weights that sum to 1, three times over:
   - **Minimum volatility:** minimise `wᵀ Σ w`.
   - **Maximum Sharpe:** maximise the Sharpe ratio. This is the tangency portfolio, where the capital market line from the risk-free rate touches the frontier.
   - **Efficient frontier:** for 50 target returns between the minimum-volatility portfolio and the best single asset, the lowest possible volatility.

## Results

| | Return | Volatility | Sharpe |
|---|---:|---:|---:|
| Minimum volatility (solved) | 8.75% | 9.50% | 0.693 |
| Minimum volatility (best of 10,000 random) | 8.86% | 9.68% | 0.693 |
| Maximum Sharpe (solved) | 16.94% | 12.94% | 1.142 |
| Maximum Sharpe (best of 10,000 random) | 14.69% | 11.98% | 1.046 |

| Weights | Min volatility | Max Sharpe |
|---|---:|---:|
| SPY | 23.2% | |
| QQQ | | 39.2% |
| EFA | 11.1% | |
| TLT | 39.2% | |
| GLD | 26.5% | 60.8% |

IWM, EEM and VNQ get no weight in either portfolio.

What the numbers show:

- **Diversification cuts risk.** The minimum-volatility portfolio (9.5%) is far less volatile than its least volatile holding, gold (14.8%). TLT barely returned anything over the decade, but it moves differently from stocks, so it takes the largest weight.
- **Random search gets close to the minimum and misses the maximum.** The lowest-volatility random portfolio comes within 0.2 points of the solved one (9.68% against 9.50%), but the best random Sharpe ratio falls well short (1.046 against 1.142). The maximum-Sharpe portfolio holds only two assets, and uniformly random weights are almost never that concentrated. In the chart, the cloud never reaches the upper part of the frontier. Random sampling gives a good picture of the trade-off but makes a poor optimizer.
- **The maximum-Sharpe portfolio is a bet on the past.** It holds only QQQ and gold, the two best performers of 2016-2025.

## Out-of-sample backtest

The results above are in-sample: the weights were chosen with all ten years of data in view, including the years they are judged on. The backtest asks what would have happened without that hindsight.

At the end of each month it estimates expected returns and the covariance matrix from the trailing three years only, solves for the weights, and holds them through the next month, letting them drift with prices. Trading costs of 10 basis points are charged on everything bought and sold. The first three years only feed the first estimate, so returns run from February 2019 to December 2025.

![Growth of $1, drawdowns and the max-Sharpe weights over time](docs/backtest.png)

| 2019-02 to 2025-12 | CAGR | Volatility | Sharpe | Max drawdown | Turnover a year |
|---|---:|---:|---:|---:|---:|
| Max Sharpe | 15.0% | 13.6% | 0.91 | -30.5% | 269% |
| Min volatility | 9.6% | 10.7% | 0.66 | -27.0% | 67% |
| Equal weight | 10.8% | 15.1% | 0.58 | -27.3% | 29% |
| SPY only | 16.1% | 19.8% | 0.72 | -33.7% | 0% |
| Max Sharpe, hindsight | 20.1% | 14.2% | 1.18 | -21.4% | 30% |

The hindsight row holds the max-Sharpe weights solved on all 2016-2025 data for the whole period. Nobody could have held that portfolio; it shows how much hindsight is worth.

What the backtest shows:

- **Hindsight flatters the method.** Choosing weights without seeing the future cut the Sharpe ratio from 1.18 to 0.91 and annual growth from 20.1% to 15.0%.
- **It still beat SPY on risk-adjusted terms.** The real max-Sharpe strategy ran at two-thirds of SPY's volatility, with a smaller worst drawdown and a higher Sharpe ratio (0.91 against 0.72). SPY still grew slightly faster.
- **Correlations change.** Going into 2022 the strategy held about 40% in long-term Treasuries, because over the previous three years bonds had risen when stocks fell. In 2022 both fell together and the strategy lost 24%, more than SPY.
- **The weights are unstable.** The max-Sharpe portfolio was 95% SPY in January 2024 and 74% gold a year later. Small changes in the estimated returns swing the answer, so the strategy trades 2.7 times its value a year. At 10 basis points that costs about 0.27% a year.

## Limitations

- **Estimation error.** Expected returns estimated from history are noisy, and the optimizer leans hardest on the assets whose returns are most overstated. Small changes in the inputs can move the weights a lot. This is the best-known weakness of mean-variance optimization.
- **Backward-looking.** Ten years of returns say little about the next ten. The backtest avoids hindsight, but its seven years are still one sample, not a forecast.
- **Long-only, with simple costs.** No short selling or leverage. The backtest charges a flat 10 basis points on turnover and ignores taxes, bid-ask spreads that widen in a crisis, and the price impact of large trades.
- **Volatility as risk.** The model only sees variance. It ignores fat tails, drawdowns and correlations that rise in a crisis.

## Usage

Requires Python 3.11+.

```bash
pip install -e .
python -m markowitz                       # 10,000 portfolios, seed 0, writes docs/frontier.png
python -m markowitz --portfolios 50000 --seed 7 --risk-free 0.04
python -m markowitz.backtest              # 3-year lookback, 10 bps costs, writes docs/backtest.png
python -m markowitz.backtest --lookback-years 5 --cost-bps 20
```

The price data is stored in `data/`, so results are reproducible and nothing is downloaded. To refresh it from Yahoo Finance:

```bash
pip install -e '.[fetch]'
python -m markowitz.prices
```

To run the tests and linter:

```bash
pip install -e '.[dev]'
pytest
ruff check . && ruff format --check .
```

## Layout

| File | Does |
|---|---|
| `markowitz/prices.py` | Downloads, stores and loads prices; the risk-free rate |
| `markowitz/estimate.py` | Daily returns, expected returns, covariance matrix |
| `markowitz/portfolio.py` | Return, volatility and Sharpe ratio of a portfolio |
| `markowitz/simulate.py` | Random portfolios |
| `markowitz/optimize.py` | Minimum volatility, maximum Sharpe, efficient frontier |
| `markowitz/backtest.py` | Walk-forward backtest and its command line |
| `markowitz/performance.py` | Growth, volatility, Sharpe ratio, drawdowns, calendar-year returns |
| `markowitz/plot.py` | The charts |
| `markowitz/__main__.py` | The command line |

## How it was built

One pull request per step, each with its own tests:

1. [#1](https://github.com/owen-alderson/markowitz/pull/1) Package, tests and CI
2. [#2](https://github.com/owen-alderson/markowitz/pull/2) Price data
3. [#3](https://github.com/owen-alderson/markowitz/pull/3) Expected returns and the covariance matrix
4. [#4](https://github.com/owen-alderson/markowitz/pull/4) Random portfolios
5. [#5](https://github.com/owen-alderson/markowitz/pull/5) The optimizer and the efficient frontier
6. [#6](https://github.com/owen-alderson/markowitz/pull/6) The chart
7. [#7](https://github.com/owen-alderson/markowitz/pull/7) Command line and write-up

## License

MIT
