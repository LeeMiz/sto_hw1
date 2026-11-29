# Project status

## Assignment and scope

The assignment asks us to choose a 2026 stock portfolio that maximizes expected annual profit on $1,000,000 of initial capital. The assignment progresses through baseline linear optimization, an approximate risk constraint, the exact nonlinear risk constraint, borrowing, whole shares, short sales, sensitivity analysis and recommendations.

**Completed through Model 1.** The data preparation pipeline and baseline MILP are implemented, tested and documented. The baseline results are recorded under `outputs/baseline/`.

## Completed data work

- Pinned the official Slickcharts Dow Jones archive to December 27, 2025 at 14:43:55 UTC. The archive search found no valid capture from December 28 through December 31. The first 20 rows define the candidate universe. Published ranks and weights serve only to identify candidates.
- Collected Yahoo Finance Adjusted Close through December 31, 2025 and kept ChartExchange opening prices for January 2, 2026 in a separate input. The requested historical window starts January 1, 2000.
- Screened stocks for at least eight years between valid price observations and at least 2,016 valid daily returns. Returns require positive finite prices on consecutive NYSE sessions. All 20 candidates passed.
- Estimated arithmetic daily returns on the intersection of eligible return dates. The 4,475 common observations run from March 20, 2008 through December 31, 2025. Annual means and sample covariance use a multiplier of 252, and sample volatility uses the square root of 252. Sample variance and covariance use `ddof=1`. The covariance matrix is symmetric, positive semidefinite within tolerance, and ticker-aligned.

## Model 1 formulation

For each stock, `p_i` is its opening purchase price and `mu_i` is its annual return estimate. The variables are continuous nonnegative shares `x_i`, binary stock selection `y_i`, and continuous cash `C`.

```text
maximize sum(p_i * x_i * mu_i)
subject to sum(p_i * x_i) + C = 1,000,000
           4 <= sum(y_i) <= 8
           120,000 * y_i <= p_i * x_i <= 500,000 * y_i for each stock
           C >= 100,000
           x_i >= 0 and continuous, y_i in {0,1}
```

SciPy MILP minimizes the negative profit objective. Weights are stock investment divided by initial capital, including cash in the denominator. Cash carries zero return and risk. Model 1 allows fractional long positions funded with initial capital. Risk is evaluated after solving. Eight positions are infeasible because their combined minimum is $960,000 and the stock budget is at most $900,000.

## Results and verification

| Holding | Investment | Weight |
| --- | ---: | ---: |
| NVDA | $500,000 | 50% |
| AMZN | $160,000 | 16% |
| AAPL | $120,000 | 12% |
| CRM | $120,000 | 12% |
| Cash | $100,000 | 10% |

Expected annual profit is **$344,329.32**, expected annual return is **34.432932%**, and annual volatility is **32.681879%**. Annual portfolio variance is **0.1068105242**. The official risk ratio is **0.949146**, which satisfies its bound of 1 in the post-solve assessment. Zero-risk-free-rate Sharpe is **1.053579**.

HiGHS returned an optimal result with a zero relative gap. An independent calculation checked each feasible stock count and matched the MILP allocation and objective. All 18 baseline validation checks and 24 automated tests passed. [Model report](outputs/baseline/baseline_model_report.md) · [Solver diagnostics](outputs/baseline/solver_report.md) · [Data validation](outputs/data_validation_report.md)

## Planned work and open decisions

Start Model 2 by confirming the direction and domain of the assignment’s risk ratio and then specifying and validating a linear approximation. The official instructions show `sigma_p / mu_p <= 1`. The draft shows `mu_p / sigma_p <= 1`, under which the current solution exceeds 1. Model 1 marks the official risk check inapplicable for nonpositive or near-zero expected return. Confirm the treatment of those cases before imposing a risk constraint.

Pending later stages include the exact nonlinear risk constraint, borrowing, whole shares, short sales and sensitivity analysis. Clarify the loan cost convention, the weight denominator under leverage and short sales, and the application of position limits to shorts. The draft's positive weight bounds presently rule out negative holdings.

## Code map

| File | Responsibility |
| --- | --- |
| `main.py` | Replays or collects market data, screens candidates and exports processed inputs |
| `src/data_collection.py` | Reads the pinned universe and historical and opening quote providers |
| `src/data_processing.py` | Aligns trading sessions, calculates returns and estimates annual inputs |
| `src/validation.py` | Validates coverage, ordering and covariance |
| `run_baseline.py` | Runs Model 1 and writes the portfolio and validation reports |
| `src/baseline_model.py` | Loads and aligns inputs, solves the MILP, checks the allocation independently and computes risk |
| `tests/test_pipeline.py`, `tests/test_baseline_model.py` | Validate data and baseline calculations |

## Course materials outside GitHub

Obtain the official `Proj1-PM2027_V1.docx` from the course platform or instructor and request the team’s `עבודה בסטוכסטיים.docx` formulation through the agreed course or team channel. The assignment refers to lecture slides and the stock-selection and approximate-constraints examples. Obtain those materials from the course platform for Model 2. The assignment and draft remain separate from this repository.
