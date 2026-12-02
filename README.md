# 2026 portfolio optimization

This university assignment uses historical stock data to maximize expected annual net profit on a $1 million portfolio under selection, risk, and financing constraints.

## Data

Slickcharts supplied the archived Dow Jones universe, Yahoo Finance supplied adjusted closing prices from the 2000–2025 acquisition window, and ChartExchange supplied opening prices on January 2, 2026. Annual expected returns and covariance were estimated from 4,475 common daily return observations from March 20, 2008 through December 31, 2025, using 252 trading days per year.

The original model inputs are `stock_parameters.csv` and `covariance_matrix.csv`. The public repository contains code, saved results, and figures. The input files and raw vendor downloads are held separately. [Input details](DATA_SETUP.md)

## Models

| Model | Scope |
| --- | --- |
| 1 | Baseline MILP with continuous long positions and no Sharpe constraint. |
| 2 | Full portfolio with borrowing, whole shares and short sales, using a conservative tangent approximation. |
| 3 | Baseline with the exact nonlinear Sharpe constraint. |
| 4 | Model 3 with optional borrowing. |
| 5 | Model 4 with whole shares. |
| 6 | Full exact model with long and short positions. |

The Sharpe ratio is expected annual portfolio return, net of applicable interest, divided by annual portfolio standard deviation. The original cap is 1. The preliminary long-only tangent model supplies a reference direction to Model 2 and a warm start to Model 3.

## Experiments and results

The seven sensitivity experiments vary the Sharpe cap, loan cap, maximum position weight, maximum stock count, loan interest rate, minimum cash, and minimum position weight one factor at a time. The archived results include three feasible tight-Sharpe scenarios with open optimality gaps. [Sensitivity tables and figures](results/sensitivity)

The supplementary experiment sets the maximum stock weight to 60%, the Sharpe cap to 1.10, and volatility at or below the Model 6 level. The **portfolio selected for submission** is the one in the final report. It earns $671,780.02. A later validation replay found a feasible portfolio earning $674,128.35 under the same limits, contradicting the original run's optimality claim. Both results are preserved separately. [Supplementary results](results/recommendation)

## Repository guide

- `src/` and the root `run_*.py` files contain model code and entry points.
- `sensitivity_analysis/` contains the scenario and plotting code. `outputs/` and `results/` contain saved model and experiment outputs.
- `tests/` contains validation tests. [Report-to-code mapping](docs/model_report_mapping.md) · [Model holdings](results/model_holdings)

Python 3.12 and [requirements.txt](requirements.txt) describe the reference environment. To recreate the sensitivity figures from the saved tables, install the dependencies and run `python reproduce_report_figures.py`. Model reruns require the original local inputs and the sequence in [DATA_SETUP.md](DATA_SETUP.md).
