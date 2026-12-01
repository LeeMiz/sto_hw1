"""Solve the exact Model 3 MIQCP and export independently validated results."""

import json
from pathlib import Path

import pandas as pd
import pyscipopt

from src.baseline_model import load_inputs
from src.model3 import DOLLAR_TOL, GAP_TARGET, SHARPE_TOL, TIME_LIMIT, solve, validate_portfolio

ROOT = Path(__file__).resolve().parent
RISK_FIELDS = ["selected_stock_count", "stock_investment", "cash", "expected_annual_profit",
               "expected_annual_return", "annual_variance", "annual_standard_deviation",
               "sharpe_zero_risk_free_rate", "post_solve_sharpe_compliance"]


def selected(portfolio):
    return portfolio.loc[portfolio["selection"] > .5]


def write_reports(output, summary, diagnostics, checks, comparison, selected_portfolio):
    table = "\n".join(
        f"| {ticker} | {row.shares:,.6f} | ${row.investment_amount:,.2f} | {row.portfolio_weight:.6%} |"
        for ticker, row in selected_portfolio.iterrows()
    )
    report = r"""# Model 3 exact Sharpe constraint

Model 3 adds exact Sharpe to the Model 1 budget, cash, stock-count and position
limits. Stock selection is binary and share quantities are continuous and
nonnegative. Cash earns zero. All inputs come from the original processed files.

```latex
w_i = p_i x_i/B,\qquad B=1{,}000{,}000
\max Z=B\mu^\top w
\sum_i w_i+C/B=1,\qquad C\ge100{,}000
4\le\sum_i y_i\le8,\qquad 0.12y_i\le w_i\le0.50y_i
x_i\ge0,\qquad y_i\in\{0,1\}
\sigma_p^2=w^\top\Sigma w,\qquad S_p=\mu^\top w/\sqrt{w^\top\Sigma w}\le1
(\mu^\top w)^2\le w^\top\Sigma w
```

The annual covariance is positive definite, and at least four positive positions
are required, so volatility is positive. The smallest eligible mean is positive
and positions are nonnegative, so expected return is also positive. Squaring
preserves the inequality exactly. The resulting quadratic has curvature of both
signs and is solved as a nonconvex MIQCP. The formulation uses no tangent
approximation. The solver maximizes fractional expected return for numerical
scaling. All objective bounds below are converted to USD.

## Portfolio

| Ticker | Shares | Investment | Weight |
| --- | ---: | ---: | ---: |
"""
    report += table + f"""

- Stock investment — ${summary['stock_investment']:,.2f}.
- Cash — ${summary['cash']:,.2f}.
- Expected annual profit — ${summary['expected_annual_profit']:,.6f}.
- Expected annual return — {summary['expected_annual_return']:.8%}.
- Exact annual variance — {summary['annual_variance']:.12f}.
- Exact annual standard deviation — {summary['annual_standard_deviation']:.8%}.
- Exact Sharpe — {summary['sharpe_zero_risk_free_rate']:.12f}. Accepted tolerance on the ratio is {SHARPE_TOL:g}.

## Comparison

Model 1 supplies the initial global upper bound. The independently validated
archived preliminary Model 2 portfolio supplies the warm start and initial
feasible lower bound. The comparison CSV records both benchmarks, including
holdings, exact risk and their respective solver statuses.

- Profit change from Model 1 — ${comparison.loc['model3', 'profit_change_vs_model1_usd']:,.6f}.
- Profit change from the preliminary Model 2 — ${comparison.loc['model3', 'profit_change_vs_preliminary_usd']:,.6f}.
- Final globally valid upper bound — ${summary['global_upper_bound_usd']:,.6f}.
- Remaining objective gap — ${summary['absolute_gap_usd']:,.6f} ({summary['relative_gap']:.9%}).
- Conclusion — {summary['optimality_conclusion']}.

All {len(checks)} reported independent validation checks passed. Exact variance,
standard deviation and Sharpe were recalculated using the original covariance
matrix and unrounded portfolio weights.
"""
    (output / "model3_report.md").write_text(report, encoding="utf-8")
    disposition = (
        "The global gap target was met."
        if summary["relative_gap"] <= GAP_TARGET
        else "A longer solve is worth considering if the remaining dollar gap matters for the report."
    )
    (output / "solver_report.md").write_text(f"""# Model 3 solver report

- Backend — SCIP through PySCIPOpt {pyscipopt.__version__}.
- Termination status — {diagnostics['solver_status']}.
- Time limit — {TIME_LIMIT} seconds.
- Solver elapsed time — {diagnostics['solver_seconds']:.3f} seconds.
- Nodes — {diagnostics['solver_nodes']}.
- Relative gap target — {GAP_TARGET:g}.
- SCIP feasibility tolerance — 1e-9.
- Warm start stored by SCIP — {diagnostics['warm_start_stored']}.
- Independently validated warm-start profit — ${summary['initial_feasible_lower_bound_usd']:,.10f}.
- Initial global upper bound from Model 1 — ${summary['baseline_upper_bound_usd']:,.10f}.
- Best validated feasible profit — ${summary['expected_annual_profit']:,.10f}.
- SCIP global dual upper bound — ${diagnostics['scip_dual_upper_bound']:,.10f}.
- Final upper bound — ${summary['global_upper_bound_usd']:,.10f}.
- Absolute gap — ${summary['absolute_gap_usd']:,.10f}.
- Relative gap (USD gap divided by the absolute feasible objective) — {summary['relative_gap']:.12g}.
- SCIP-reported relative gap — {diagnostics['solver_gap']:.12g}.
- Conclusion — {summary['optimality_conclusion']}.

{disposition}
""", encoding="utf-8")


def main():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    benchmarks = {}
    for name, directory in [("model1", "baseline"), ("preliminary_model2", "preliminary_model2")]:
        path = ROOT / "outputs" / directory
        portfolio = pd.read_csv(path / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
        metrics = pd.read_csv(path / "portfolio_summary.csv").iloc[0]
        benchmarks[name] = portfolio, metrics
    base_profit = benchmarks["model1"][1]["expected_annual_profit"]
    warm, saved = benchmarks["preliminary_model2"]
    validated_warm = validate_portfolio(stocks, covariance, warm["shares"].to_numpy(),
                                        warm["selection"].to_numpy(), saved["cash"],
                                        saved["expected_annual_profit"])
    if not validated_warm[2]["passed"].all():
        raise ValueError("The archived warm start failed independent Model 3 validation")
    warm_profit = validated_warm[1]["expected_annual_profit"]
    diagnostics, candidates = solve(stocks, covariance, *validated_warm[:2], base_profit)
    if diagnostics["solver_status"] in ("infeasible", "unbounded", "inforunbd"):
        raise RuntimeError(f"Unexpected SCIP status with verified warm start: {diagnostics}")
    portfolio, summary, checks = max(
        (candidate for candidate in [validated_warm, *candidates] if candidate[2]["passed"].all()),
        key=lambda candidate: candidate[1]["expected_annual_profit"],
    )
    profit = summary["expected_annual_profit"]
    upper = min(base_profit, diagnostics["scip_dual_upper_bound"])
    if upper < profit - 1e-5:
        raise RuntimeError("Global upper bound is below a validated feasible objective")
    # Reconcile sub-cent floating-point residuals conservatively.
    upper = max(upper, profit)
    gap = upper - profit
    relative = gap / abs(profit)
    if diagnostics["solver_status"] == "optimal" and relative <= GAP_TARGET:
        conclusion = "Globally optimal within solver tolerances"
    elif relative <= GAP_TARGET:
        conclusion = "Best feasible portfolio is globally within the target gap"
    else:
        conclusion = "Best validated feasible portfolio with remaining global gap"
    summary.update(diagnostics, initial_feasible_lower_bound_usd=warm_profit,
                   baseline_upper_bound_usd=base_profit, global_upper_bound_usd=upper,
                   absolute_gap_usd=gap, relative_gap=relative, optimality_conclusion=conclusion)
    checks = pd.concat([checks, pd.DataFrame([
        ("at_least_validated_warm_start_usd", profit - warm_profit, profit >= warm_profit - DOLLAR_TOL),
        ("within_baseline_upper_bound_usd", base_profit - profit, profit <= base_profit + DOLLAR_TOL),
        ("global_bound_not_below_feasible_profit", gap, gap >= 0),
    ], columns=checks.columns)], ignore_index=True)
    if not checks["passed"].all():
        raise RuntimeError("Best portfolio failed objective bound checks")

    comparison = []
    for name, (allocation, metrics) in [*benchmarks.items(), ("model3", (portfolio, summary))]:
        status = {"model1": "optimal baseline MILP", "preliminary_model2": "optimal tangent MILP",
                  "model3": diagnostics["solver_status"]}[name]
        comparison.append({"model": name, "solver_status": status,
                           "global_upper_bound_usd": base_profit if name == "model1" else upper if name == "model3" else None,
                           "relative_gap": 0.0 if name == "model1" else relative if name == "model3" else None,
                           "optimality_scope": {"model1": "baseline MILP", "preliminary_model2": "finite-tangent MILP",
                                               "model3": conclusion}[name],
                           "allocation_usd": json.dumps(selected(allocation)["investment_amount"].to_dict()),
                           **{key: metrics[key] for key in RISK_FIELDS},
                           "profit_change_vs_model1_usd": metrics["expected_annual_profit"] - base_profit,
                           "profit_change_vs_preliminary_usd": metrics["expected_annual_profit"] - warm_profit})
    comparison = pd.DataFrame(comparison).set_index("model")
    output = ROOT / "outputs/model3"
    output.mkdir(parents=True, exist_ok=True)
    selection = selected(portfolio)
    selection.to_csv(output / "selected_portfolio.csv")
    portfolio.to_csv(output / "portfolio_all_stocks.csv")
    pd.DataFrame([summary]).to_csv(output / "portfolio_summary.csv", index=False)
    checks.to_csv(output / "constraint_validation.csv", index=False)
    comparison.to_csv(output / "model_comparison.csv")
    write_reports(output, summary, diagnostics, checks, comparison, selection)
    print(f"Model 3 profit ${profit:,.6f}; upper bound ${upper:,.6f}; relative gap {relative:.8g}.")


if __name__ == "__main__":
    main()
