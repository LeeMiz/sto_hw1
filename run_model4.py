"""Solve Model 4 and export the exact Sharpe results beside earlier models."""

import json
from pathlib import Path

import pandas as pd
import pyscipopt

from src.baseline_model import load_inputs
from src.model3 import GAP_TARGET, SHARPE_TOL, TIME_LIMIT
from src.model4 import solve, validate_portfolio

ROOT = Path(__file__).resolve().parent


def selected(frame):
    return frame.loc[frame["selection"] > .5]


def compare(warm, start, portfolio, summary):
    columns = [
        "selected_stock_count", "stock_investment", "cash", "loan", "annual_interest_cost",
        "expected_annual_gross_profit", "expected_annual_net_profit", "expected_annual_return",
        "annual_variance", "annual_standard_deviation", "sharpe_zero_risk_free_rate",
        "post_solve_sharpe_compliance",
    ]
    records = []
    for name, allocation, metrics in [("model3", warm, start), ("model4", portfolio, summary)]:
        change = metrics["expected_annual_net_profit"] - start["expected_annual_net_profit"]
        holdings = selected(allocation)
        records.append({
            "model": name, "selected_stocks": ",".join(holdings.index),
            "allocation_usd": json.dumps(holdings["investment_amount"].to_dict()),
            **{key: metrics[key] for key in columns},
            "net_profit_change_usd": change,
            "relative_net_profit_change": change / start["expected_annual_net_profit"],
        })
    return pd.DataFrame(records)


def write_reports(output, summary, holdings, comparison, checks):
    table = "\n".join(
        f"| {ticker} | {row.shares:,.6f} | ${row.investment_amount:,.2f} | {row.portfolio_weight:.6%} |"
        for ticker, row in holdings.iterrows()
    )
    report = r"""# Model 4 exact Sharpe with an optional loan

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
"""
    change = comparison.iloc[1]
    report += table + f"""

- Investment — ${summary['stock_investment']:,.2f}.
- Cash — ${summary['cash']:,.2f}.
- Loan — ${summary['loan']:,.2f}.
- Annual interest — ${summary['annual_interest_cost']:,.2f}.
- Expected gross profit — ${summary['expected_annual_gross_profit']:,.6f}.
- Expected net profit — ${summary['expected_annual_net_profit']:,.6f}.
- Expected net return — {summary['expected_annual_return']:.8%}.
- Exact annual variance — {summary['annual_variance']:.12f}.
- Exact annual volatility — {summary['annual_standard_deviation']:.8%}.
- Exact Sharpe — {summary['sharpe_zero_risk_free_rate']:.12f} with tolerance {SHARPE_TOL:g}.

The exports retain raw solver precision. Validation uses a one-cent tolerance
for dollar bounds. A sub-cent residual at an active bound can therefore appear
in the CSV while the displayed amount rounds to the bound.

## Comparison with Model 3

Model 3's solution with zero borrowing was independently validated and supplied
to SCIP as a warm start. The Model 4 net profit change is
${change.net_profit_change_usd:,.6f} ({change.relative_net_profit_change:+.6%}).
The solver report documents the global bound and {len(checks)} independent
validation checks.
"""
    (output / "model4_report.md").write_text(report, encoding="utf-8")
    (output / "solver_report.md").write_text(f"""# Model 4 solver report

- Backend — SCIP via PySCIPOpt {pyscipopt.__version__}.
- Status — {summary['solver_status']}.
- Elapsed time — {summary['solver_seconds']:.3f} seconds.
- Initial time limit — {TIME_LIMIT} seconds.
- Nodes — {summary['solver_nodes']}.
- Target relative gap — {GAP_TARGET:g}.
- Solver feasibility tolerance — 1e-9.
- Warm start stored — {summary['warm_start_stored']}.
- Verified lower bound from Model 3 — ${summary['model3_lower_bound_usd']:,.10f}.
- Analytic initial upper bound — ${summary['initial_upper_bound_usd']:,.10f}.
- Analytic lower bound on net return — {summary['net_return_lower_bound']:.10%}.
- Best validated net profit — ${summary['expected_annual_net_profit']:,.10f}.
- Global upper bound — ${summary['global_upper_bound_usd']:,.10f}.
- Absolute gap — ${summary['absolute_gap_usd']:,.10f}.
- Relative gap, divided by the absolute feasible objective — {summary['relative_gap']:.12g}.
- Solver-reported gap — {summary['solver_gap']:.12g}.
- Independent validation — {checks.passed.sum()} of {len(checks)} checks passed.
- Conclusion — {summary['optimality_conclusion']}.
""", encoding="utf-8")


def main():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    previous = ROOT / "outputs/model3"
    prior = pd.read_csv(previous / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
    metrics = pd.read_csv(previous / "portfolio_summary.csv").iloc[0]
    warm = validate_portfolio(stocks, covariance, prior.shares.to_numpy(), prior.selection.to_numpy(),
                              metrics.cash, 0, metrics.expected_annual_profit)
    if not warm[2].passed.all():
        raise ValueError("Model 3 failed independent zero-loan Model 4 validation")
    result, candidates = solve(stocks, covariance, *warm[:2])
    if result["solver_status"] in ("infeasible", "unbounded", "inforunbd"):
        raise RuntimeError(f"Unexpected solver status with validated warm start: {result}")
    portfolio, summary, checks = max(
        (candidate for candidate in [warm, *candidates] if candidate[2].passed.all()),
        key=lambda candidate: candidate[1]["expected_annual_net_profit"],
    )
    profit = summary["expected_annual_net_profit"]
    upper = result["initial_upper_bound_usd"]
    if result["scip_upper_bound_usd"] is not None:
        upper = min(upper, result["scip_upper_bound_usd"])
    if upper < profit - 1e-5:
        raise RuntimeError("Solver upper bound is below the validated portfolio")
    upper = max(upper, profit)
    gap = upper - profit
    relative = gap / abs(profit)
    start = warm[1]["expected_annual_net_profit"]
    if result["solver_status"] == "optimal" and relative <= GAP_TARGET:
        conclusion = "Globally optimal within solver tolerances"
    elif relative <= GAP_TARGET:
        conclusion = "Best feasible portfolio is globally within the target gap"
    else:
        conclusion = "Best validated feasible portfolio with remaining global gap"
    summary.update(result, model3_lower_bound_usd=start, global_upper_bound_usd=upper,
                   absolute_gap_usd=gap, relative_gap=relative, optimality_conclusion=conclusion)
    checks = pd.concat([checks, pd.DataFrame([
        ("at_least_model3_profit", profit - start, profit >= start),
        ("global_upper_bound_validated", gap, upper >= profit),
    ], columns=checks.columns)], ignore_index=True)
    if not checks.passed.all():
        raise RuntimeError("Model 4 failed final objective checks")
    comparison = compare(*warm[:2], portfolio, summary)
    output = ROOT / "outputs/model4"
    output.mkdir(parents=True, exist_ok=True)
    holdings = selected(portfolio)
    holdings.to_csv(output / "selected_portfolio.csv")
    portfolio.to_csv(output / "portfolio_all_stocks.csv")
    pd.DataFrame([summary]).to_csv(output / "portfolio_summary.csv", index=False)
    checks.to_csv(output / "constraint_validation.csv", index=False)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    write_reports(output, summary, holdings, comparison, checks)
    print(f"Model 4 net profit ${profit:,.6f}; global upper bound ${upper:,.6f}; gap {relative:.8g}.")


if __name__ == "__main__":
    main()
