# Model 4 exact Sharpe with an optional loan

Model 4 preserves the Model 3 stock selection, cash and position constraints.
Share quantities are continuous and nonnegative. The only added decision is
the continuous loan (L), with deterministic annual interest of 5%.
Position weights use initial capital (B=1{,}000{,}000).

```latex
w_i=p_i x_i/B,\quad 0\le L\le500{,}000,\quad C\ge100{,}000
B\sum_i w_i+C=B+L
4\le\sum_i y_i\le8,\quad 0.12y_i\le w_i\le0.50y_i
x_i\ge0,\quad y_i\in\{0,1\}
R_{\mathrm{net}}=\mu^\top w-0.05 L/B,\qquad \max Z=B R_{\mathrm{net}}
\sigma^2=w^\top\Sigma w,\qquad S=R_{\mathrm{net}}/\sqrt{w^\top\Sigma w}\le1
R_{\mathrm{net}}^2\le w^\top\Sigma w
```

The covariance matrix is positive definite and stock weights are nonzero.
Since the minimum estimated return is positive and total stock weight is at
least 0.48, net return is at least (0.48\min_i\mu_i-0.05(0.5)).
This bound is positive for the frozen inputs. Squaring the Sharpe inequality
therefore preserves the exact feasible set. Cash and fixed interest contribute
no variance. SCIP solves the resulting nonconvex MIQCP.

## Portfolio

| Ticker | Shares | Investment | Weight |
| --- | ---: | ---: | ---: |
| AAPL | 510.680745 | $139,032.83 | 13.903283% |
| CRM | 984.781764 | $260,967.17 | 26.096717% |
| AMZN | 2,161.321002 | $500,000.00 | 50.000000% |
| NVDA | 2,633.796886 | $500,000.00 | 50.000000% |

- Investment — $1,400,000.00.
- Cash — $100,000.00.
- Loan — $500,000.00.
- Annual interest — $25,000.00.
- Expected gross profit — $486,718.202279.
- Expected net profit — $461,718.202236.
- Expected net return — 46.17182022%.
- Exact annual variance — 0.213183697404.
- Exact annual volatility — 46.17182013%.
- Exact Sharpe — 1.000000002046 with tolerance 1e-08.

The exports retain raw solver precision. Validation uses a one-cent tolerance
for dollar bounds. A sub-cent residual at an active bound can therefore appear
in the CSV while the displayed amount rounds to the bound.

## Comparison with Model 3

Model 3's solution with zero borrowing was independently validated and supplied
to SCIP as a warm start. The Model 4 net profit change is
$135,284.249718 (+41.443069%).
The solver report documents the global bound and 19 independent
validation checks.
