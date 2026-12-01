# Model 6 full exact Sharpe formulation

Model 6 adds integer short positions to Model 5. Stock and loan inputs are
unchanged. Funds from short sales can finance stock purchases or cash.
The individual bounds apply to absolute position value relative to initial
capital. No collateral or trading fees are added.

```latex
w_i=p_i(x_i^+-x_i^-)/B,\qquad x_i^+,x_i^-\in\mathbb Z_{\ge0}
0.12By_i^\pm\le p_ix_i^\pm\le0.50By_i^\pm,\qquad y_i^\pm\in\{0,1\}
y_i^++y_i^-\le1,\qquad4\le\sum_i(y_i^++y_i^-)\le8
B\sum_iw_i+C=B+L,\qquad C\ge100{,}000,\qquad 0\le L\le500{,}000
R_{\mathrm{net}}=\mu^\top w-0.05L/B,\qquad\max Z=B R_{\mathrm{net}}
\sigma^2=w^\top\Sigma w,\qquad S=R_{\mathrm{net}}/\sigma\le1
R_{\mathrm{net}}\ge0,\qquad R_{\mathrm{net}}^2\le w^\top\Sigma w
```

The full original feasible set can include negative net returns. A separately
validated feasible portfolio already earns positive net profit, so every
negative-return point is strictly inferior and the nonnegative restriction
preserves every global optimum. The covariance matrix is positive definite and
at least four positions are nonzero, so volatility is positive. On the retained
domain the squared form is exactly equivalent to the Sharpe constraint.
The full covariance, including all cross terms of signed positions, is used.

## Portfolio

| Ticker | Direction | Signed shares | Signed investment | Signed weight |
| --- | --- | ---: | ---: | ---: |
| V | long | 1429 | $499,964.23 | 49.996423% |
| IBM | short | -1611 | $-479,369.16 | -47.936916% |
| AAPL | long | 1836 | $499,851.00 | 49.985100% |
| CRM | long | 1886 | $499,790.00 | 49.979000% |
| AMZN | long | 2161 | $499,925.74 | 49.992574% |
| JNJ | short | -2417 | $-499,883.94 | -49.988394% |
| HON | short | -614 | $-120,153.66 | -12.015366% |
| NVDA | long | 2633 | $499,848.72 | 49.984872% |

- Cash — $100,000.000000.
- Loan — $499,972.930000.
- Annual interest — $24,998.646500.
- Long exposure — $2,499,379.69.
- Short exposure — $1,099,406.76.
- Gross stock exposure — $3,598,786.45.
- Net stock exposure — $1,399,972.93.
- Expected gross profit — $634,808.443147.
- Expected net profit — $609,809.796647.
- Expected net return — 60.98097966%.
- Exact annual variance — 0.375599323470.
- Exact annual volatility — 61.28615859%.
- Exact Sharpe — 0.995020426598.

## Comparisons and certification

Both Model 5 and the official full Model 2 passed independent Model 6 feasibility
checks. The better validated portfolio, model2, was offered
to SCIP. The effect of introducing short selling relative to Model 5 is a change
of $148,143.272615
(+32.08880543%) in expected net profit.

Relative to the official full Model 2, the observed improvement is
$0.000000 (+0.00000000%).
From the verified lower bound and global upper bound, the difference between the
full exact optimum and the official Model 2 objective is bounded between
$0.000000
and $0.000000.
When the solver gap is open, the observed improvement is only a lower bound on
the true approximation gap. Globally optimal within solver tolerances.

Exact Sharpe uses tolerance 1e-08. Dollar constraints use one-cent
validation tolerance. Integer shares are reconstructed only after checking raw
integrality. All 20 final checks passed.
