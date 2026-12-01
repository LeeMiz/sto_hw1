# Model 5 exact Sharpe with integer shares

The only change from Model 4 is whole, nonnegative share quantities. The loan
and cash variables remain continuous, regular stock selection remains binary,
and stock weights are measured relative to initial capital.

```latex
B=1{,}000{,}000,\quad x_i\in\mathbb{Z}_{\ge0},\quad w_i=p_ix_i/B
0\le L\le500{,}000,\quad C\ge100{,}000,\quad B\sum_iw_i+C=B+L
4\le\sum_i y_i\le8,\quad 0.12y_i\le w_i\le0.50y_i,\quad y_i\in\{0,1\}
R_{\mathrm{net}}=\mu^\top w-0.05L/B,\quad \max Z=B R_{\mathrm{net}}
S=R_{\mathrm{net}}/\sqrt{w^\top\Sigma w}\le1
R_{\mathrm{net}}^2\le w^\top\Sigma w
```

The covariance is positive definite and selected positions are nonzero.
The lower bound on net return is (0.48\min_i\mu_i-0.025), positive for
the original inputs. Consequently the squared inequality is equivalent to the
original Sharpe constraint. SCIP solves the exact nonconvex MIQCP.

Integer share bounds are the ceiling and floor of the dollar bounds divided
by each purchase price, using integer cents. For the warm start, a small
neighborhood of whole-share counts around Model 4 is searched on its stock
support. For each fixed basket, the loan is the smallest nonnegative amount
meeting both the budget with minimum cash and exact Sharpe. Each admissible
basket is compared on net profit, and the best is validated independently.

## Portfolio

| Ticker | Shares | Purchase price | Expected return | Investment | Weight | Expected profit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AAPL | 511 | $272.25 | 28.619711% | $139,119.75 | 13.911975% | $39,815.67 |
| CRM | 985 | $265.00 | 24.288133% | $261,025.00 | 26.102500% | $63,398.10 |
| AMZN | 2161 | $231.34 | 30.206896% | $499,925.74 | 49.992574% | $151,012.05 |
| NVDA | 2633 | $189.84 | 46.501775% | $499,848.72 | 49.984872% | $232,438.53 |

- Stock investment — $1,399,919.21.
- Cash — $100,037.19069270.
- Loan — $499,956.40069270.
- Annual interest — $24,997.820035.
- Expected gross profit — $486,664.344066.
- Expected net profit — $461,666.524032.
- Expected net return — 46.16665240%.
- Exact annual variance — 0.213135979411.
- Exact annual volatility — 46.16665240%.
- Exact Sharpe — 1.000000000000.

## Comparison with Model 4

The reduction in expected annual net profit is $51.678204
(0.01119259%). The comparison CSV lists financing,
risk, stock counts and signed profit changes. For each incumbent, validation
first checks the raw integrality error, then reconstructs exact whole shares
and recalculates the portfolio from the original prices and covariance.
Dollar checks use a one-cent tolerance and exact Sharpe uses 1e-08.
All 20 final validation checks passed.
