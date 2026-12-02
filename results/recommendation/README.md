# Supplementary portfolio results

## Selected for submission

The final report, pages 34–36, presents the saved portfolio with expected annual net profit of $671,780.02, annual volatility of 61.0709%, and Sharpe of 1.1000. [Holdings](holdings.csv) · [Summary](summary.csv) · [Validation](validation.csv)

## Later validation replay

A separate replay found a feasible portfolio with expected annual net profit of $674,128.35, annual volatility of 61.2844%, and Sharpe of 1.1000. [Replay holdings](replay_check_holdings.csv) · [Replay summary](replay_check.csv)

The saved runs use identical processed inputs, the same objective and constraints, the same solver settings, and the same full-precision Model 6 volatility ceiling (0.612861585898815). The original used a portfolio from the screening stage as a warm start. The replay used the saved report portfolio. The solver logs show different search paths. They do not establish which internal operation caused the inconsistent bounds.

The replay gained $2,348.34 in net profit. Its gross expected profit fell by $1,106.54 and its annual interest cost fell by $3,454.88. The feasible replay contradicts the original run's reported optimality for the selected portfolio. The original numerical result and its archived solver status are preserved.
