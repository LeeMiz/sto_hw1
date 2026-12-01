# Data setup

GitHub contains the implementation, pinned direct Python dependencies, tests and aggregate reports. The vendor source data and the generated market-data tables are local. Repository access does not grant data redistribution rights.

## Environment and repository access

Install Git and Python 3.12, then clone the repository when you have access. The reference run used Python 3.12.14. All direct packages, including SciPy with its bundled HiGHS backend, are listed in `requirements.txt`. Pip installs their transitive dependencies. Windows setup:

```powershell
git clone https://github.com/LeeMiz/sto_hw1.git
cd sto_hw1
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Open the cloned `sto_hw1` folder in Codex and use the repo-local Python environment. On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python` for the commands below.

## Exact inputs for replay

An authorized copy of the original archive and per-stock input CSVs is the most direct way to reproduce the reported numbers. Put these files under the clone's `data/raw/`. Keep the filename capitalization shown below.

| Path or pattern | Required content |
| --- | --- |
| `data/raw/slickcharts-20251227.html` | Pinned Slickcharts archive replay for December 27, 2025 at 14:43:55 UTC. The collector accepts HTML and gzip-encoded replay bytes. |
| `data/raw/<TICKER>_history.csv` | One file per ticker. Required columns are `Date` and `Adj Close`. Provide the original Yahoo Finance historical sample through December 31, 2025 for exact replay. |
| `data/raw/<TICKER>_opening.csv` | One file per ticker. Required columns are `Date` and `Open`. The required date is `2026-01-02` and the quote is the USD session open from ChartExchange. |
| `data/raw/universe_snapshot.csv` | Optional provenance cache. If available, keep the original file to preserve the original retrieval date. The loader reconstructs the candidate table from the archived HTML. |

In archive rank order, the 20 ticker stems are `GS`, `CAT`, `MSFT`, `AXP`, `V`, `HD`, `AMGN`, `UNH`, `JPM`, `SHW`, `MCD`, `IBM`, `TRV`, `AAPL`, `CRM`, `AMZN`, `BA`, `JNJ`, `HON`, and `NVDA`. Use ISO dates (`YYYY-MM-DD`). Preserve full input precision and the provider columns in the original cache.

## Authorized regeneration

If you have authorized access to fetch the source inputs, run `main.py` from the cloned project. It creates the directories, checks the timestamp on the pinned Wayback replay, and retrieves the Yahoo Finance historical series and ChartExchange opening quotes where local input files are absent. The required snapshot, data sources, and scope are recorded in the source code and archive evidence. [Pinned archive](https://web.archive.org/web/20251227144355id_/https://www.slickcharts.com/dowjones) Â· [Yahoo Finance data providers](https://help.yahoo.com/kb/SLN2310.html) Â· [ChartExchange policies](https://chartexchange.com/policies/) Â· [Slickcharts terms](https://www.slickcharts.com/terms)

Provider access failures appear in `outputs/data_validation_report.md`. If one occurs, obtain that input through authorized provider access or an authorized copy of the original file, then rerun. Fresh adjusted prices can reflect later corrections or adjustments. Identical results are expected when the original inputs and reference package versions are used. Use the default run to reuse cached inputs.

## Reproduce and verify

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe run_baseline.py
.\.venv\Scripts\python.exe -m pytest -q
```

1. `main.py` should report **Passed**. It generates all six CSVs in `data/processed/`: `stock_universe.csv`, `historical_prices.csv`, `historical_returns.csv`, `common_historical_returns.csv`, `stock_parameters.csv` and `covariance_matrix.csv`.
2. For a baseline-only run, place an authorized copy of `stock_parameters.csv` and `covariance_matrix.csv` in `data/processed/` before invoking `run_baseline.py`. The full test suite also checks the other four processed CSVs, the raw opening CSVs and the passing data-validation report. Run data preparation first to generate these artifacts.
3. With the original inputs, compare the new baseline run to the checked-in summary. Expect four stocks, $100,000 cash, approximately $344,329.32 in annual expected profit, and an assignment risk ratio of about 0.949146. The baseline report should show 18 of 18 validation checks, and the full test suite should pass all 24 tests. [Reference summary](outputs/baseline/portfolio_summary.csv)

## Files excluded from GitHub

| Local path | Reason |
| --- | --- |
| `data/raw/` | Archived HTML, downloaded JSON and quote pages, cached vendor prices and the extracted universe. Redistribution permission was unverified. Source JSON and quote HTML are optional when the required CSVs already exist. |
| `data/processed/` | Dataset extracts and derived tables generated from local inputs, including provider price fields and historical price and return series. |
| `outputs/baseline/portfolio_all_stocks.csv`, `outputs/baseline/selected_portfolio.csv` | Recreated by the baseline run and contain provider purchase quotes. |
| `outputs/baseline_before_coverage_refinement/` | Prior local comparison backup. It is unnecessary for running the current model. |
| Assignment Word files and local tooling files | Obtain the assignment and team draft separately. Create the environment locally. Credentials, IDE settings and caches belong on each collaborator's machine. |

The final supplementary portfolio can be audited with `python run_recommendation.py` after the Model 6 run. Published aggregate tables and report-equivalent figures can be replayed without vendor inputs using `python reproduce_report_figures.py`.
