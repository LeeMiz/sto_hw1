# 2026 portfolio optimization

This Operations Research project uses historical equity data to optimize a $1 million portfolio. It compares a baseline MILP, a conservative linear approximation, and exact nonlinear models for stock selection, financing and integer long and short positions.

| Reported model | Expected annual profit after applicable interest |
| --- | ---: |
| 1. Baseline continuous long positions | $344,329.32 |
| 2. Full portfolio with the conservative tangent approximation | $609,809.80 |
| 3. Exact Sharpe constraint | $326,433.95 |
| 4. Exact Sharpe constraint with borrowing | $461,718.20 |
| 5. Borrowing and whole long shares | $461,666.52 |
| 6. Exact full model including whole short shares | $609,809.80 |
| Supplementary experiment: 60% position cap, 1.10 Sharpe cap, and Model 6 volatility ceiling | $671,780.02 |

The supplementary portfolio achieves 61.0709% volatility versus 61.2862% for Model 6 and increases gross exposure from $3.60 million to $4.65 million. It requires approval for two revised constraints. The archived run reported optimality for the chosen limits. A validation replay returned a separately validated feasible portfolio at $674,128.35 under those same limits. This conflicts with the archived run's optimality claim. The reported portfolio is preserved. See the [replay check](results/recommendation/replay_check.csv).

## Setup and verification

Install Python 3.12, then clone and install the dependencies. These commands assume the repository is accessible to your GitHub account.

```bash
git clone https://github.com/LeeMiz/sto_hw1.git
cd sto_hw1
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 on PowerShell or source .venv/bin/activate on Unix.
python -m pip install -r requirements.txt
python -m pip check
```

[Data setup](DATA_SETUP.md) documents the 20-ticker historical Slickcharts universe, Yahoo Finance adjusted closes for the 2000â€“2025 acquisition window, and ChartExchange opening prices on January 2, 2026. The model estimates returns and covariance from 4,475 common daily observations from March 20, 2008 through December 31, 2025. Annualization uses 252 trading days. Obtain the historical inputs through authorized access or restore the exact authorized snapshot locally. Provider-driven revisions can change fresh downloads.

```bash
python main.py
python run_baseline.py
python run_preliminary_model2.py
python run_model2.py
python run_model3.py
python run_model4.py
python run_model5.py
python run_model6.py
python run_recommendation.py
python -m pytest -q
```

The preliminary tangent script generates warm-start inputs for Models 2 and 3. The preliminary experiment has no separate result in the final report. The last script audits the saved recommendation against the original covariance and purchase parameters. Add `--solve` to re-optimize that scenario separately.

## Sensitivity and files

Run `python reproduce_report_figures.py` to regenerate the report-equivalent sensitivity figures from the saved public result tables. The seven one-factor experiments and certified-range Tornado comparison are under [results/sensitivity](results/sensitivity). The three open Sharpe scenarios are feasible incumbents with global upper bounds. The report-style plots use archived checkpoints near 4,000 seconds. Their exact Word-image source data were unavailable.

The model entry points call `src/`. The original solver and sweep code is in `sensitivity_analysis/`. [Model outputs](outputs) show the saved stage results, and [results/recommendation](results/recommendation) records the supplementary portfolio, solver settings, and independent checks. The OFAT command `python -m sensitivity_analysis.run_experiments --experiment N` reruns one of experiments 1â€“7 with the documented 300-second original scenario budget. Archived tighter Sharpe checkpoints can require substantially more computation. Plotting the saved figures avoids rerunning the optimizations.

## Formulation notes

The report and implementation use expected annual net return divided by annual portfolio standard deviation with zero risk-free return. The assignment's printed ratio puts the quantities in the opposite order. See the [report-to-code mapping](docs/model_report_mapping.md) for the mathematical interpretation, validation scope and known reproduction limits.
