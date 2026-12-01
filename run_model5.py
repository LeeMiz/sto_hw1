"""Run exact integer-share Model 5 and publish independently verified results."""

from pathlib import Path

import pandas as pd
import pyscipopt

from run_model4 import compare, selected
from src.baseline_model import load_inputs
from src.model3 import DOLLAR_TOL, GAP_TARGET, SHARPE_TOL, TIME_LIMIT
from src.model5 import INTEGER_TOL, integer_warm_start, solve

ROOT = Path(__file__).resolve().parent


def write_reports(output, summary, holdings, comparison, checks):
    table = "\n".join(
        f"| {ticker} | {row.shares} | ${row.purchase_price:.2f} | {row.expected_annual_return:.6%} | "
        f"${row.investment_amount:,.2f} | {row.portfolio_weight:.6%} | ${row.expected_annual_profit:,.2f} |"
        for ticker, row in holdings.iterrows()
    )
    report = r"""# Model 5 exact Sharpe with integer shares

The only change from Model 4 is whole, nonnegative share quantities. The loan
and cash variables remain continuous, regular stock selection remains binary,
and stock weights are measured relative to initial capital.

```latex
B=1{,}000{,}000,\quad x_i\in\mathbb{Z}_{\ge0},\quad w_i=p_ix_i/B
0\le L\le500{,}000,\quad C\ge100{,}000,\quad B\sum_iw_i+C=B+L
4\le\sum_i y_i\le8,\quad 0.12y_i\le w_i\le0.50y_i,\quad y_i\in\{0,1\}
R_{\mathrm{net}}=\mu^\top w-0.05L/B,\quad \max Z=B R_{\mathrm{net}}
S=R_{\mathrm{net}}/\sqrt{w^\top\Sigma w}\le1
R_{\mathrm{net}}^2\le w^\top\Sigma w
```

The covariance is positive definite and selected positions are nonzero.
The lower bound on net return is (0.48\min_i\mu_i-0.025), positive for
the original inputs. Consequently the squared inequality is equivalent to the
original Sharpe constraint. SCIP solves the exact nonconvex MIQCP.

Integer share bounds are the ceiling and floor of the dollar bounds divided
by each purchase price, using integer cents. For the warm start, a small
neighborhood of whole-share counts around Model 4 is searched on its stock
support. For each fixed basket, the loan is the smallest nonnegative amount
meeting both the budget with minimum cash and exact Sharpe. Each admissible
basket is compared on net profit, and the best is validated independently.

## Portfolio

| Ticker | Shares | Purchase price | Expected return | Investment | Weight | Expected profit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    change = comparison.iloc[1]
    report += table + f"""

- Stock investment — ${summary['stock_investment']:,.2f}.
- Cash — ${summary['cash']:,.8f}.
- Loan — ${summary['loan']:,.8f}.
- Annual interest — ${summary['annual_interest_cost']:,.6f}.
- Expected gross profit — ${summary['expected_annual_gross_profit']:,.6f}.
- Expected net profit — ${summary['expected_annual_net_profit']:,.6f}.
- Expected net return — {summary['expected_annual_return']:.8%}.
- Exact annual variance — {summary['annual_variance']:.12f}.
- Exact annual volatility — {summary['annual_standard_deviation']:.8%}.
- Exact Sharpe — {summary['sharpe_zero_risk_free_rate']:.12f}.

## Comparison with Model 4

The reduction in expected annual net profit is ${change.net_profit_reduction_usd:,.6f}
({change.relative_net_profit_reduction:.8%}). The comparison CSV lists financing,
risk, stock counts and signed profit changes. For each incumbent, validation
first checks the raw integrality error, then reconstructs exact whole shares
and recalculates the portfolio from the original prices and covariance.
Dollar checks use a one-cent tolerance and exact Sharpe uses {SHARPE_TOL:g}.
All {len(checks)} final validation checks passed.
"""
    (output / "model5_report.md").write_text(report, encoding="utf-8")
    (output / "solver_report.md").write_text(f"""# Model 5 solver report

- Backend — SCIP via PySCIPOpt {pyscipopt.__version__}.
- Status — {summary['solver_status']}.
- Runtime — {summary['solver_seconds']:.3f} seconds.
- Time limit — {TIME_LIMIT} seconds.
- Nodes — {summary['solver_nodes']}.
- Target relative gap — {GAP_TARGET:g}.
- Solver feasibility tolerance — 1e-9.
- Raw share integrality validation tolerance — {INTEGER_TOL:g}.
- Return lower bound — {summary['net_return_lower_bound']:.10%}.
- Warm start stored — {summary['warm_start_stored']}.
- Validated warm-start objective — {summary['warm_start_net_profit_usd']}.
- Model 4 upper bound — ${summary['model4_upper_bound_usd']:,.10f}.
- Best validated feasible net profit — ${summary['expected_annual_net_profit']:,.10f}.
- Global upper bound — ${summary['global_upper_bound_usd']:,.10f}.
- Absolute gap — ${summary['absolute_gap_usd']:,.10f}.
- Relative gap (absolute gap divided by absolute feasible objective) — {summary['relative_gap']:.12g}.
- SCIP-reported relative gap — {summary['solver_gap']:.12g}.
- Conclusion — {summary['optimality_conclusion']}.
""", encoding="utf-8")


def main():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    previous = ROOT / "outputs/model4"
    prior = pd.read_csv(previous / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
    metrics = pd.read_csv(previous / "portfolio_summary.csv").iloc[0].to_dict()
    model4_upper = metrics["global_upper_bound_usd"]
    warm = integer_warm_start(stocks, covariance, prior)
    diagnostics, candidates = solve(stocks, covariance, warm, model4_upper)
    valid = [candidate for candidate in [warm, *candidates] if candidate is not None and candidate[2].passed.all()]
    if not valid or diagnostics["solver_status"] in ("infeasible", "unbounded", "inforunbd"):
        raise RuntimeError(f"No validated integer solution consistent with SCIP status: {diagnostics}")
    portfolio, summary, checks = max(valid, key=lambda candidate: candidate[1]["expected_annual_net_profit"])
    profit = summary["expected_annual_net_profit"]
    upper = model4_upper
    if diagnostics["scip_upper_bound_usd"] is not None:
        upper = min(upper, diagnostics["scip_upper_bound_usd"])
    if upper < profit - 1e-5:
        raise RuntimeError("Global upper bound is below the validated incumbent")
    upper = max(profit, upper)
    absolute = upper - profit
    relative = absolute / abs(profit)
    if diagnostics["solver_status"] == "optimal" and relative <= GAP_TARGET:
        conclusion = "Globally optimal within solver tolerances"
    elif relative <= GAP_TARGET:
        conclusion = "Best feasible portfolio certified within the target gap"
    else:
        conclusion = "Best validated feasible portfolio with an open global gap"
    summary.update(diagnostics, global_upper_bound_usd=upper, absolute_gap_usd=absolute,
                   relative_gap=relative, optimality_conclusion=conclusion,
                   warm_start_net_profit_usd=None if warm is None else warm[1]["expected_annual_net_profit"])
    checks = pd.concat([checks, pd.DataFrame([
        ("within_model4_upper_bound_usd", model4_upper - profit, profit <= model4_upper + DOLLAR_TOL),
        ("global_upper_bound_usd", upper, upper >= profit),
    ], columns=checks.columns)], ignore_index=True)
    if not checks.passed.all():
        raise RuntimeError("Model 5 failed objective bound validation")
    comparison = compare(prior, metrics, portfolio, summary)
    comparison["model"] = ["model4", "model5"]
    comparison["net_profit_reduction_usd"] = -comparison["net_profit_change_usd"]
    comparison["relative_net_profit_reduction"] = -comparison["relative_net_profit_change"]
    output = ROOT / "outputs/model5"
    output.mkdir(parents=True, exist_ok=True)
    holdings = selected(portfolio)
    holdings.to_csv(output / "selected_portfolio.csv")
    portfolio.to_csv(output / "portfolio_all_stocks.csv")
    pd.DataFrame([summary]).to_csv(output / "portfolio_summary.csv", index=False)
    checks.to_csv(output / "constraint_validation.csv", index=False)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    write_reports(output, summary, holdings, comparison, checks)
    print(f"Model 5 net profit ${profit:,.6f}; upper bound ${upper:,.6f}; gap {relative:.8g}.")


if __name__ == "__main__":
    main()
