# Weaknesses and lessons

After building the optimizer and the backtest, I went back over the project the way a reviewer at a quant firm would, looking for what is wrong with it rather than what works. Some of the weaknesses change what the results can claim; others are smaller. I have not fixed most of them. This page records what they are, how big they are, and what I would do differently.

Every number here comes from `python analysis/weaknesses.py`.

## Weaknesses that change the conclusions

### 1. The edge over SPY is not statistically significant

Out of sample, the max-Sharpe strategy had a Sharpe ratio of 0.91 against SPY's 0.72. Over seven years, though, each of those numbers is uncertain by about ±0.45, more than twice the gap between them. Resampling the backtest history 2,000 times in blocks of 21 trading days puts the gap between -0.48 and 0.81 (95% interval), and in 29% of the samples SPY comes out ahead. Seven years of data cannot tell these two strategies apart.

**What I should have done:** report a confidence interval next to every Sharpe ratio, test the difference between strategies directly, and work out how long a track record would have to be before a gap this size became meaningful.

### 2. The expected returns are mostly noise

The optimizer's main input is each asset's mean return over the last three years. The standard error of a three-year mean is 8 to 12 percentage points a year (8.9 for SPY, 11.5 for QQQ), about as large as the returns themselves. The max-Sharpe portfolio is therefore mostly following whatever happened to do well recently. That explains why its weights swing so much (95% SPY in January 2024, 74% gold a year later) and why it trades 2.7 times its value every year.

Risk is much easier to estimate than return. The minimum-volatility portfolio, which uses only the covariance matrix, forecast 9.6% volatility in an average month and delivered 9.8%.

**What I should have done:** shrink the expected returns toward a common value, or replace them with a prior such as Black-Litterman, or test methods that do not need expected returns at all (minimum variance, risk parity). Shrinking the covariance matrix too (Ledoit-Wolf) would steady the weights further.

### 3. I picked the universe with hindsight

I chose the eight ETFs in 2026, already knowing that QQQ and gold were two of the best performers of the decade, and the max-Sharpe strategy's results lean heavily on those two. Even broad asset-class funds carry this bias when the list is drawn up after the fact.

**What I should have done:** define the universe by a rule written down before the test (for example, the largest fund in each asset class at the start date), using only information available at the time, and check that the results survive removing any single asset.

### 4. I ran one configuration and kept no record of choices

I chose a three-year lookback, monthly rebalancing and 10 basis points of costs without testing alternatives, and I designed the backtest after I had already seen the in-sample results. The lookback alone matters a lot: over 2021-2025, a period every lookback covers, max Sharpe scores 0.48 with a one- or two-year lookback and 0.74 with three years. I did not tune it, but I did not check it either. If I had tried several settings and reported the best, the result would be overfitted.

**What I should have done:** write the hypothesis and the test plan before looking at results, log every configuration tried, show a sensitivity grid instead of a single number, correct the best result for the number of attempts (the deflated Sharpe ratio), and keep a final stretch of data untouched until everything else was fixed.

## Smaller weaknesses

- **SPY is the wrong benchmark.** It is a single stock fund, and the strategy holds bonds and gold too. A 60/40 SPY/TLT portfolio, rebalanced monthly, is a fairer comparison; its Sharpe ratio over the same period was 0.54.
- **Correlations change in a crisis.** The risk forecast was accurate on average but not in 2022, when stocks and bonds fell together: the minimum-volatility portfolio was forecast at 10.4% volatility and realised 13.8%. Stress tests and results split by period would have shown this.
- **Daily data flatters diversification.** The portfolio is held for a month, but the correlations come from daily returns, and they differ by horizon: gold's correlation with SPY is 0.05 using daily returns and 0.16 using weekly ones, and TLT's is -0.17 daily and -0.06 weekly.
- **The data is not point-in-time.** The prices are today's split- and dividend-adjusted values from a single free source (Yahoo Finance), not what was known on each date, and nothing checks them for errors.
- **Costs are simplified.** A flat 10 basis points on turnover is conservative for funds this liquid, but there is no market impact, no capacity limit and no tax.

## Checked and fine

- **Trade timing.** The backtest trades at the same close it uses to choose the weights. Trading at the next day's close instead changes the max-Sharpe Sharpe ratio from 0.906 to 0.891.
- **The optimizer.** Maximising the Sharpe ratio directly is not a convex problem, so the solver could stop at a local maximum. Against a convex reformulation it found the true maximum in all 83 monthly windows. No window had every asset returning less than cash, a case the code does not handle.
- **Look-ahead.** A test rewrites every return after a cutoff date and checks that no earlier weights change.

## What I would do differently

1. Write down the question, the universe rule and the test plan before running anything.
2. Use point-in-time data and validate it.
3. Treat expected returns as the weakest input: shrink them, or compare against methods that do not use them.
4. Compare against simple baselines (equal weight, 60/40) as well as an index.
5. Log every configuration, and report sensitivity grids and deflated Sharpe ratios rather than single best results.
6. Report uncertainty with every performance number.
7. Keep a final holdout period untouched until the end.
