# Model inputs

The project uses the archived Slickcharts Dow Jones top 20, Yahoo Finance adjusted closing prices and ChartExchange opening prices for January 2, 2026. Historical prices were collected within 2000–2025. The model estimates use 4,475 common daily return observations from March 20, 2008 through December 31, 2025, annualized at 252 trading days.

The two inputs used by the model runners are:

| Local input | Contents |
| --- | --- |
| `data/processed/stock_parameters.csv` | Tickers, January 2026 opening prices, annual expected returns, annual standard deviations, and coverage metadata. |
| `data/processed/covariance_matrix.csv` | Annualized covariance matrix, with rows and columns keyed by ticker. |

The public repository provides the code, saved results, and figures. The original processed inputs and the vendor-source files remain local. The figure replay only needs the tables under `results/sensitivity/`.

For an optional replay with authorized local inputs, use Python 3.12 and install `requirements.txt`. Run the model entry points in this order:

```text
run_baseline.py
run_preliminary_model2.py
run_model2.py
run_model3.py
run_model4.py
run_model5.py
run_model6.py
run_recommendation.py
```

`main.py` is the original preprocessing entry point and can regenerate the processed directory when the source inputs are available. The original local source files used `data/raw/<TICKER>_history.csv` with `Date` and `Adj Close`, `data/raw/<TICKER>_opening.csv` with `Date` and `Open`, and `data/raw/slickcharts-20251227.html` for the pinned index archive. Fresh historical downloads may reflect provider revisions. [Index snapshot](https://web.archive.org/web/20251227144355id_/https://www.slickcharts.com/dowjones)
