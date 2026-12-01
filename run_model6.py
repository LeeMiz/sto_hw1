"""Run and independently validate the full exact Model 6."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyscipopt

from src.baseline_model import load_inputs
from src.model3 import GAP_TARGET, SHARPE_TOL, TIME_LIMIT
from src.model6 import assess, solve

ROOT = Path(__file__).resolve().parent


def load_benchmark(stocks, covariance, folder):
    path = ROOT / "outputs" / folder
    allocation = pd.read_csv(path / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
    summary = pd.read_csv(path / "portfolio_summary.csv").iloc[0]
    shares = allocation.shares.to_numpy()
    long = allocation.get("long_shares", pd.Series(np.maximum(shares, 0), index=stocks.index)).to_numpy()
    short = allocation.get("short_shares", pd.Series(np.maximum(-shares, 0), index=stocks.index)).to_numpy()
    flags = allocation.selection.to_numpy()
    outcome = assess(stocks, covariance, long, short, flags * (shares > 0), flags * (shares < 0),
                     summary.cash, summary.loan, summary.expected_annual_net_profit)
    if not np.allclose(shares, long - short, rtol=0, atol=1e-8):
        raise ValueError(f"{folder} archived signed shares do not match long and short shares")
    outcome[1]["solver_status"] = summary.solver_status
    outcome[1]["solver_gap"] = summary.get("solver_gap", summary.get("mip_gap"))
    return outcome


def write_reports(output, summary, holdings, comparison, diagnostics, checks):
    table = "\n".join(
        f"| {ticker} | {row.position} | {row.shares} | ${row.investment_amount:,.2f} | "
        f"{row.portfolio_weight:.6%} |" for ticker, row in holdings.iterrows()
    )
    report = r"""# Model 6 full exact Sharpe formulation

Model 6 adds integer short positions to Model 5. Stock and loan inputs are
unchanged. Funds from short sales can finance stock purchases or cash.
The individual bounds apply to absolute position value relative to initial
capital. No collateral or trading fees are added.

```latex
w_i=p_i(x_i^+-x_i^-)/B,\qquad x_i^+,x_i^-\in\mathbb Z_{\ge0}
0.12By_i^\pm\le p_ix_i^\pm\le0.50By_i^\pm,\qquad y_i^\pm\in\{0,1\}
y_i^++y_i^-\le1,\qquad4\le\sum_i(y_i^++y_i^-)\le8
B\sum_iw_i+C=B+L,\qquad C\ge100{,}000,\qquad 0\le L\le500{,}000
R_{\mathrm{net}}=\mu^\top w-0.05L/B,\qquad\max Z=B R_{\mathrm{net}}
\sigma^2=w^\top\Sigma w,\qquad S=R_{\mathrm{net}}/\sigma\le1
R_{\mathrm{net}}\ge0,\qquad R_{\mathrm{net}}^2\le w^\top\Sigma w
```

The full original feasible set can include negative net returns. A separately
validated feasible portfolio already earns positive net profit, so every
negative-return point is strictly inferior and the nonnegative restriction
preserves every global optimum. The covariance matrix is positive definite and
at least four positions are nonzero, so volatility is positive. On the retained
domain the squared form is exactly equivalent to the Sharpe constraint.
The full covariance, including all cross terms of signed positions, is used.

## Portfolio

| Ticker | Direction | Signed shares | Signed investment | Signed weight |
| --- | --- | ---: | ---: | ---: |
"""
    model2 = comparison.loc["model2"]
    full = comparison.loc["model6"]
    report += table + f"""

- Cash — ${summary['cash']:,.6f}.
- Loan — ${summary['loan']:,.6f}.
- Annual interest — ${summary['annual_interest_cost']:,.6f}.
- Long exposure — ${summary['long_exposure']:,.2f}.
- Short exposure — ${summary['short_exposure']:,.2f}.
- Gross stock exposure — ${summary['gross_stock_exposure']:,.2f}.
- Net stock exposure — ${summary['net_stock_exposure']:,.2f}.
- Expected gross profit — ${summary['expected_annual_gross_profit']:,.6f}.
- Expected net profit — ${summary['expected_annual_net_profit']:,.6f}.
- Expected net return — {summary['expected_annual_return']:.8%}.
- Exact annual variance — {summary['annual_variance']:.12f}.
- Exact annual volatility — {summary['annual_standard_deviation']:.8%}.
- Exact Sharpe — {summary['sharpe_zero_risk_free_rate']:.12f}.

## Comparisons and certification

Both Model 5 and the official full Model 2 passed independent Model 6 feasibility
checks. The better validated portfolio, {summary['warm_start_model']}, was offered
to SCIP. The effect of introducing short selling relative to Model 5 is a change
of ${full.net_profit_change_vs_model5_usd:,.6f}
({full.relative_change_vs_model5:+.8%}) in expected net profit.

Relative to the official full Model 2, the observed improvement is
${full.net_profit_change_vs_model2_usd:,.6f} ({full.relative_change_vs_model2:+.8%}).
From the verified lower bound and global upper bound, the difference between the
full exact optimum and the official Model 2 objective is bounded between
${full.net_profit_change_vs_model2_usd:,.6f}
and ${summary['global_upper_bound_usd'] - model2.expected_annual_net_profit:,.6f}.
When the solver gap is open, the observed improvement is only a lower bound on
the true approximation gap. {summary['optimality_conclusion']}.

Exact Sharpe uses tolerance {SHARPE_TOL:g}. Dollar constraints use one-cent
validation tolerance. Integer shares are reconstructed only after checking raw
integrality. All {len(checks)} final checks passed.
"""
    (output / "model6_report.md").write_text(report, encoding="utf-8")
    (output / "solver_report.md").write_text(f"""# Model 6 solver report

- Backend — SCIP via PySCIPOpt {pyscipopt.__version__}.
- Status — {diagnostics['solver_status']}.
- Runtime — {diagnostics['solver_seconds']:.3f} seconds.
- Initial time limit — {TIME_LIMIT} seconds.
- Nodes — {diagnostics['solver_nodes']}.
- SCIP feasibility tolerance — 1e-9.
- Relative gap target — {GAP_TARGET:g}.
- Warm start — {summary['warm_start_model']}. Stored by SCIP — {diagnostics['warm_start_stored']}.
- Verified Model 5 profit — ${comparison.loc['model5', 'expected_annual_net_profit']:,.10f}.
- Verified full Model 2 profit — ${model2.expected_annual_net_profit:,.10f}.
- Best validated feasible net profit — ${summary['expected_annual_net_profit']:,.10f}.
- Global upper bound — ${summary['global_upper_bound_usd']:,.10f}.
- Absolute gap — ${summary['absolute_gap_usd']:,.10f}.
- Relative gap (absolute gap divided by absolute feasible objective) — {summary['relative_gap']:.12g}.
- SCIP-reported relative gap — {diagnostics['solver_gap']:.12g}.
- Conclusion — {summary['optimality_conclusion']}.
""", encoding="utf-8")


def main():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    benchmarks = {name: load_benchmark(stocks, covariance, name) for name in ("model5", "model2")}
    for name, (_, _, checks) in benchmarks.items():
        if not checks.passed.all():
            raise ValueError(f"{name} failed exact Model 6 checks: {checks.loc[~checks.passed, 'check'].tolist()}")
    warm_name = max(benchmarks, key=lambda name: benchmarks[name][1]["expected_annual_net_profit"])
    warm = benchmarks[warm_name]
    diagnostics, candidates = solve(stocks, covariance, warm)
    if diagnostics["solver_status"] in ("infeasible", "unbounded", "inforunbd"):
        raise RuntimeError(f"Unexpected SCIP status with validated incumbent: {diagnostics}")
    portfolio, summary, checks = max(
        (candidate for candidate in [warm, *candidates] if candidate[2].passed.all()),
        key=lambda candidate: candidate[1]["expected_annual_net_profit"],
    )
    profit = summary["expected_annual_net_profit"]
    upper = diagnostics["initial_upper_bound_usd"]
    if diagnostics["scip_upper_bound_usd"] is not None:
        upper = min(upper, diagnostics["scip_upper_bound_usd"])
    if upper < profit - 1e-5:
        raise RuntimeError("Global upper bound is below a validated feasible objective")
    upper = max(upper, profit)
    gap = upper - profit
    relative = gap / abs(profit)
    if diagnostics["solver_status"] == "optimal" and relative <= GAP_TARGET:
        conclusion = "Globally optimal within solver tolerances"
    elif relative <= GAP_TARGET:
        conclusion = "Best feasible portfolio certified within the target gap"
    else:
        conclusion = "Best validated feasible portfolio with an open global gap"
    start = warm[1]["expected_annual_net_profit"]
    summary = summary.copy()
    summary.update(diagnostics, warm_start_model=warm_name, initial_feasible_lower_bound_usd=start,
                   global_upper_bound_usd=upper, absolute_gap_usd=gap, relative_gap=relative,
                   optimality_conclusion=conclusion)
    checks = pd.concat([checks, pd.DataFrame([
        ("verified_positive_warm_start_lower_bound", start, start > 0 and profit >= start),
        ("global_upper_bound_ge_validated_objective", upper, upper >= profit),
    ], columns=checks.columns)], ignore_index=True)
    if not checks.passed.all():
        raise RuntimeError("Final objective checks failed")

    comparison = []
    for name, (allocation, metrics, audit) in [*benchmarks.items(), ("model6", (portfolio, summary, checks))]:
        holdings = allocation.loc[allocation.shares != 0]
        record = {"model": name, "selected_stocks": ",".join(holdings.index),
                  "allocation_usd": json.dumps(holdings.investment_amount.to_dict()),
                  "exact_model6_validation_passed": audit.passed.all(), **metrics}
        for benchmark in ("model5", "model2"):
            reference = benchmarks[benchmark][1]["expected_annual_net_profit"]
            change = metrics["expected_annual_net_profit"] - reference
            record[f"net_profit_change_vs_{benchmark}_usd"] = change
            record[f"relative_change_vs_{benchmark}"] = change / reference
        comparison.append(record)
    comparison = pd.DataFrame(comparison).set_index("model")
    output = ROOT / "outputs/model6"
    output.mkdir(parents=True, exist_ok=True)
    holdings = portfolio.loc[portfolio.shares != 0]
    holdings.to_csv(output / "selected_portfolio.csv")
    portfolio.to_csv(output / "portfolio_all_stocks.csv")
    pd.DataFrame([summary]).to_csv(output / "portfolio_summary.csv", index=False)
    checks.to_csv(output / "constraint_validation.csv", index=False)
    comparison.to_csv(output / "model_comparison.csv")
    write_reports(output, summary, holdings, comparison, diagnostics, checks)
    print(f"Model 6 net profit ${profit:,.6f}; upper bound ${upper:,.6f}; gap {relative:.8g}.")


if __name__ == "__main__":
    main()
