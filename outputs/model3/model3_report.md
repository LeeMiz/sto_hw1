# Model 3 exact Sharpe constraint

Model 3 adds exact Sharpe to the Model 1 budget, cash, stock-count and position
limits. Stock selection is binary and share quantities are continuous and
nonnegative. Cash earns zero. All inputs come from the original processed files.

```latex
w_i = p_i x_i/B,\qquad B=1{,}000{,}000
\max Z=B\mu^\top w
\sum_i w_i+C/B=1,\qquad C\ge100{,}000
4\le\sum_i y_i\le8,\qquad 0.12y_i\le w_i\le0.50y_i
x_i\ge0,\qquad y_i\in\{0,1\}
\sigma_p^2=w^\top\Sigma w,\qquad S_p=\mu^\top w/\sqrt{w^\top\Sigma w}\le1
(\mu^\top w)^2\le w^\top\Sigma w
```

The annual covariance is positive definite, and at least four positive positions
are required, so volatility is positive. The smallest eligible mean is positive
and positions are nonnegative, so expected return is also positive. Squaring
preserves the inequality exactly. The resulting quadratic has curvature of both
signs and is solved as a nonconvex MIQCP. The formulation uses no tangent
approximation. The solver maximizes fractional expected return for numerical
scaling. All objective bounds below are converted to USD.

## Portfolio

| Ticker | Shares | Investment | Weight |
| --- | ---: | ---: | ---: |
| GS | 168.937824 | $149,341.04 | 14.934104% |
| CRM | 493.052693 | $130,658.96 | 13.065896% |
| AMZN | 518.717040 | $120,000.00 | 12.000000% |
| NVDA | 2,633.796882 | $500,000.00 | 50.000000% |

- Stock investment — $900,000.00.
- Cash — $100,000.00.
- Expected annual profit — $326,433.952518.
- Expected annual return — 32.64339525%.
- Exact annual variance — 0.106559124834.
- Exact annual standard deviation — 32.64339517%.
- Exact Sharpe — 1.000000002451. Accepted tolerance on the ratio is 1e-08.

## Comparison

Model 1 supplies the initial global upper bound. The independently validated
archived preliminary Model 2 portfolio supplies the warm start and initial
feasible lower bound. The comparison CSV records both benchmarks, including
holdings, exact risk and their respective solver statuses.

- Profit change from Model 1 — $-17,895.367757.
- Profit change from the preliminary Model 2 — $3,877.783749.
- Final globally valid upper bound — $326,433.952518.
- Remaining objective gap — $0.000000 (0.000000000%).
- Conclusion — Globally optimal within solver tolerances.

All 17 reported independent validation checks passed. Exact variance,
standard deviation and Sharpe were recalculated using the original covariance
matrix and unrounded portfolio weights.
