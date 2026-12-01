# Model 1 baseline linear optimization

## Formulation

`x_i` is the continuous nonnegative share quantity, `y_i` is the binary selection flag,
and `C` is cash. Fractional shares are allowed. The baseline excludes requirements B, F, G and H.
Risk is assessed after solving. The model uses cash and long stock positions funded by initial capital.

```text
maximize sum(p_i * x_i * mu_i)
subject to sum(p_i * x_i) + C = 1,000,000
           4 <= sum(y_i) <= 8
           120,000 * y_i <= p_i * x_i <= 500,000 * y_i
           C >= 100,000
           x_i >= 0, y_i binary
```

Weights use initial capital of $1,000,000, including cash. Cash has zero return,
variance and covariance. The published Dow Jones weights only identify the input
universe. SciPy minimizes the negative dollar-profit objective.

## Optimal allocation

| Ticker | Shares | Investment | Weight | Expected annual profit |
| --- | ---: | ---: | ---: | ---: |
| AAPL | 440.771350 | $120,000.00 | 12.00% | $34,343.65 |
| CRM | 452.830189 | $120,000.00 | 12.00% | $29,145.76 |
| AMZN | 691.622720 | $160,000.00 | 16.00% | $48,331.03 |
| NVDA | 2,633.796882 | $500,000.00 | 50.00% | $232,508.87 |

- Selected stocks — 4.
- Stock investment — $900,000.00.
- Cash — $100,000.00 (10.00%).
- Expected annual profit — $344,329.32.
- Expected annual portfolio return — 34.432932%.
- Annual variance — 0.1068105242.
- Annual standard deviation — 32.681879%.

## Independent optimality check

For any fixed number of selected stocks, moving an allocation from a lower-return
stock to an unselected higher-return stock preserves feasibility and increases
profit. Select the top expected returns for each feasible cardinality, give each
the 12% minimum, then put incremental dollars into the highest positive return
with remaining capacity. The gain from any extra dollar is its stock's expected
return, so an exchange from a lower to a higher positive return improves profit.
Unspent cash earns zero. Eight stocks would require at least $960,000,
which exceeds the $900,000 stock budget. This follows from the original bounds.

| Selected stocks | Best expected annual profit |
| ---: | ---: |
| 4 | $344,329.32 |
| 5 | $322,468.15 |
| 6 | $292,681.61 |
| 7 | $262,478.99 |

The MILP objective matches the best value in the table. The largest per-stock
dollar difference from the independent best allocation is $0.00000000.
An objective match suffices in the event of tied optimal allocations.

## Post-solve risk assessment

The expected portfolio return is `mu_p = sum(w_i * mu_i)`. Variance is
`w.T @ covariance @ w` using ticker-aligned annual covariances. Standard deviation
is the square root of variance. The project uses Sharpe `S_p = mu_p / sigma_p`
with a zero risk-free rate and a threshold of 1.

- Feasible under the enforced Model 1 constraints — **yes**.
- Conventional Sharpe ratio — 1.053579.
- Post-solve compliance with the omitted Sharpe bound — **violated**.

The post-solve compliance flag is informational and has no effect on baseline
feasibility or optimality. A negative expected return gives a negative Sharpe
ratio when volatility is positive. Volatility at or below 1e-9 in decimal units
is reported as undefined. The threshold is checked against the unrounded ratio.
