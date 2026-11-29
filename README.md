# Dow Jones portfolio data preparation

This Python project prepares inputs and solves Model 1 of an academic assignment on stochastic portfolio optimization for 2026. Data collection, eligibility screening and estimation are complete. The latest validated data run used 20 Dow Jones candidates and 4,475 common daily returns.

The repository includes the pipeline, tests and aggregate analysis results. Provider snapshots, cached market prices, processed market-data files and the original Word documents are local inputs and artifacts. Obtain data through access permitted by the providers. [Yahoo Finance data providers](https://help.yahoo.com/kb/SLN2310.html) · [ChartExchange policies](https://chartexchange.com/policies/) · [Slickcharts terms](https://www.slickcharts.com/terms)

For a handover, start with [PROJECT_STATUS.md](PROJECT_STATUS.md) for the current baseline and pending decisions, and [DATA_SETUP.md](DATA_SETUP.md) for the exact local inputs and reproduction checks.

## Run

Use Python 3.12. On Windows, from the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe run_baseline.py
.\.venv\Scripts\python.exe -m pytest -q
```

Collaborators can clone with `git clone https://github.com/LeeMiz/sto_hw1.git` after accepting the GitHub invitation. On a fresh clone, the first preparation run obtains missing inputs and generates `data/processed/`. If a provider blocks a download, consult `outputs/data_validation_report.md` and obtain the missing inputs through authorized access before rerunning. An authorized copy of the original input cache in `data/raw/` gives the closest reproduction of the reported results. A fresh download can reflect provider corrections. Run the baseline and the full test suite after data preparation passes.

Use an existing Python 3.12 executable to create the environment if the Windows launcher cannot find Python. The project environment on this workstation was created from the bundled Python runtime. The default run reuses the local snapshots and downloads missing inputs. Use `--refresh` to fetch new Yahoo observations. Refreshing can change adjusted prices when a provider applies corporate actions or corrections. The archive and previously saved January 2 quotes remain pinned. The pipeline writes the failure to the validation report and exits with a nonzero status if common-sample checks or critical input validation fail. Processed outputs from the last successful run remain on disk in that case.

## Files

| Path | Purpose |
| --- | --- |
| `main.py` | Download or replay inputs, apply the exchange calendar, estimate parameters and write validation results |
| `src/data_collection.py` | Parse Slickcharts and ChartExchange and download Yahoo daily data |
| `src/data_processing.py` | Validate and align prices, measure coverage, calculate returns and annualize statistics |
| `src/validation.py` | Check candidate count, ordering, dates and covariance properties |
| `tests/test_pipeline.py` | Unit tests and checks that recompute the saved results |
| `data/raw/` | Source snapshots and per-ticker extracts for reproducible replay |
| `data/processed/stock_universe.csv` | The 20 archived Slickcharts candidates by rank, with decimal weights and provenance |
| `data/processed/historical_prices.csv` | Daily adjusted closing prices in USD in rank order |
| `data/processed/historical_returns.csv` | Daily arithmetic returns in rank order, before filtering to common estimation dates |
| `data/processed/common_historical_returns.csv` | Exact common sample used for all annual estimates |
| `data/processed/stock_parameters.csv` | Coverage, eligibility, purchase price, annual estimates and input issues for each candidate |
| `data/processed/covariance_matrix.csv` | Annual covariance with eligible tickers on both axes in rank order |
| `outputs/data_validation_report.md` | Run status, coverage and gaps, large price moves, matrix diagnostics and source errors |
| `outputs/slickcharts_archive_search.md` | Archive queries, search results and timestamp verification |
| `outputs/baseline_before_coverage_refinement/` | Previous five processed CSVs and validation report for comparison |

## Sources and dates

- The universe uses the verified capture from December 27, 2025 at 14:43:55 UTC. Wayback's exact capture index returned no captures for December 28–31. The loader accepts dated captures of the official URL through December 31 UTC and uses the pinned HTML. The first 20 rows in Slickcharts order define the candidate universe. Published ranks and index weights are provenance for candidate selection only. Portfolio weights and the future objective use the optimization model and estimated inputs. [Archive verification](outputs/slickcharts_archive_search.md)
- The [Yahoo Finance](https://finance.yahoo.com/) daily chart feed supplies **Adjusted Close** for January 1, 2000 through December 31, 2025, inclusive. The collector supports yfinance with `auto_adjust=False` as a fallback. The adjustment reflects the provider's treatment of splits and distributions. The saved observations are retrospective data. A later uniform adjustment multiplier cancels in the ratio of two earlier prices, subject to rounding. Historical revisions remain possible because a point-in-time Yahoo snapshot was unavailable.
- The USD **Open** comes from the [ChartExchange historical table](https://chartexchange.com/symbol/nasdaq-hon/historical/) for January 2, the first session of 2026 on the [NYSE calendar](https://www.nyse.com/trade/hours-calendars). Opening quotes represent entry at the start of the session. Where direct access returned a verification page, the January 2 OHLC row was recovered from the indexed copy and saved with its source URL and retrieval method. Later rows visible on some raw source pages are outside the model inputs. Honeywell illustrates why the original share price matters. ChartExchange reports $195.69 on January 2, and the issuer confirms that a spin-off and reverse split later changed the share basis on June 29. [Honeywell announcement](https://investor.honeywell.com/news-releases/news-release-details/honeywell-technologies-launches-independent-pure-play-automation)

## Statistical methodology

Eligibility requires that the last valid historical price reach at least the eighth anniversary of the first valid historical price and that the stock have at least 2,016 valid daily returns (8 × 252). A valid January 2 opening price is also required for portfolio inputs. The displayed years equal elapsed calendar days divided by 365.2425. Expected sessions count the NYSE sessions from the first through last valid price dates inclusive. Missing sessions equal expected sessions minus valid prices, and percentage coverage is 100 times valid prices divided by expected sessions. Excluded stocks are recorded with their reasons and the candidate list stays fixed.

Let `P[i,t]` be the adjusted close for stock `i` on exchange session `t`. The daily arithmetic return is `r[i,t] = P[i,t] / P[i,t-1] - 1`, where `t-1` is the immediately preceding exchange session. Both observations must be finite and strictly positive. Missing sessions and invalid prices stay blank. A gap removes returns requiring either of its endpoints. Pre-listing periods remain blank.

Let `T` be the intersection of valid daily return dates across eligible stocks, and let `n = |T|`. The common sample must have at least 2,016 return dates and its last date must reach the eighth anniversary of its first date. If either condition fails, the run reports the observed sample and stops before estimation, with the eligible list intact. The three estimates use exactly the dates in `common_historical_returns.csv`. Per-stock intersection losses are the stock's valid return count minus `n`. The full price and return histories remain in separate CSVs.

```text
mean_daily[i] = sum over t in T of r[i,t] / n
expected_annual_return[i] = 252 * mean_daily[i]
annual_covariance[i,j] = 252 / (n - 1) *
    sum over t in T of (r[i,t] - mean_daily[i]) * (r[j,t] - mean_daily[j])
annual_standard_deviation[i] = sqrt(annual_covariance[i,i])
```

The convention is 252 trading sessions per year. Arithmetic scaling estimates an annual return from the daily mean. Variance scaling assumes daily serial dependence is negligible. The outputs use decimals, so 0.15 represents 15%. The covariance matrix must be finite, symmetric within an absolute tolerance of `1e-12`, and positive semidefinite within a minimum eigenvalue tolerance of `-1e-10`. The report flags large moves for review and retains the provider observations.

## Model 1 baseline linear optimization

Run from the project directory using the validated processed data:

```powershell
.\.venv\Scripts\python.exe run_baseline.py
.\.venv\Scripts\python.exe -m pytest -q
```

`src/baseline_model.py` loads and aligns the input CSVs, runs the SciPy MILP, evaluates risk, and checks the result against a separate return-ordered allocation calculation. The model maximizes expected annual dollar profit for long-only fractional holdings. Stock and cash weights use the initial $1,000,000 as the denominator. The official risk ratio is evaluated after solving.

| Path under `outputs/baseline/` | Purpose |
| --- | --- |
| `portfolio_all_stocks.csv` | Reusable stock solution with ticker labels, raw fractional shares, selection flags, investments, weights and profits |
| `selected_portfolio.csv` | Holdings with positive investment and their contribution to the objective |
| `portfolio_summary.csv` | Cash and portfolio totals, annual return and volatility, assignment ratio and zero-rate Sharpe ratio |
| `constraint_validation.csv` | Feasibility, objective and risk recalculation checks against unrounded values |
| `solver_report.md` | SciPy/HiGHS status, bounds, gap and validation count |
| `baseline_model_report.md` | Equations, solution, independent proof and post-solve risk assessment |

The shares and binary flags in `portfolio_all_stocks.csv` together with cash from `portfolio_summary.csv` give the full decision vector for reuse.

## Open questions for later optimization stages

- The assignment displays `sigma_p / mu_p <= 1` while the draft displays `mu_p / sigma_p <= 1`. These imply opposite bounds when both quantities are positive. Confirm the intended ratio, sign domain and behavior at a zero denominator.
- The draft allows negative integer holdings but imposes `0.12 y_i <= p_i x_i / 1,000,000 <= 0.50 y_i`, which precludes a negative selected holding. Confirm how the assignment's weight limits apply to shorts and how short proceeds affect available cash.
- Confirm the weight denominator under leverage and shorts. The draft fixes it at initial equity. Its objective is annual profit in dollars, which is equivalent to maximizing the rate on initial equity under that fixed denominator.
- The draft indexes tickers 1 through 20 but some sums start at 0. Its expected-return summation also typesets the weight as the summand with the stock mean following the operator. Each stock contributes its weight times its own mean.
- The official text describes the loan using both 5% interest and a 0.95 figure. The draft subtracts a dollar interest expense of `0.05 L`. Clarify the intended convention before modeling borrowing.
