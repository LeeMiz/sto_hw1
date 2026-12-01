"""Run the initial and refined conservative Sharpe MILPs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from src.baseline_model import DOLLAR_TOL, load_inputs
from src.preliminary_model2 import SHARPE_TOL, assess, solve_model2, tangent_coefficients

ROOT = Path(__file__).resolve().parent
IMPROVEMENT_THRESHOLD = 1.0
MAX_REFINEMENTS = 2
SELECTED_COLUMNS = [
    "company_name", "purchase_price", "shares", "investment_amount", "portfolio_weight",
    "expected_annual_return", "expected_annual_profit",
]


def holdings(frame):
    return frame.loc[frame["selection"] > .5]


def allocations(frame):
    return json.dumps(holdings(frame)["investment_amount"].to_dict())


def write_reports(output, analysis, summary, reduction, reduction_pct, stop, selected):
    table = "\n".join(
        f"| {label} | {row.reference_count} | {row.expected_annual_profit:,.2f} | "
        f"{row.sharpe_zero_risk_free_rate:.8f} | {row.annual_standard_deviation:.8f} | "
        f"{row.approximated_annual_standard_deviation:.8f} | "
        f"{row.absolute_approximation_error:.8g} | {row.relative_approximation_error:.6%} | "
        f"{row.solver_seconds:.4f} |"
        for label, row in analysis.iterrows()
    )
    report = r"""# Model 2 conservative Sharpe approximation

## Formulation

All Model 1 constraints remain in effect. The solver uses stock and cash weights instead
of dollar holdings for numerical scaling. With initial capital $B=1{,}000{,}000$,
weights recover the same fractional shares via the first equation below. Only stock
selection and tangent selection are binary. Cash earns zero and contributes no risk.

```latex
w_i = p_i x_i/B,\qquad c=C/B
\max\ B\mu^\top w
\sum_i w_i+c=1,\qquad c\ge0.10,\qquad 4\le\sum_i y_i\le8
0.12y_i\le w_i\le0.50y_i,\qquad y_i\in\{0,1\}
\mu_p=\mu^\top w,\qquad \sigma_p^2=w^\top\Sigma w,\qquad
S_p=\frac{\mu_p}{\sqrt{w^\top\Sigma w}}\le1
```

For reference direction $r_k$ the exact covariance matrix determines the tangent
coefficients. Cauchy–Schwarz bounds every tangent by the exact standard deviation.
Equality holds at its reference. The maximum of a finite set of tangents is still
a lower bound, so the feasible set from the approximation is conservative.

```latex
g_k=\frac{\Sigma r_k}{\sqrt{r_k^\top\Sigma r_k}},\qquad
\ell_k(w)=g_k^\top w,\qquad
\widehat{\sigma}_p=\max_k\ell_k(w)\le\sigma_p
\sum_k z_k=1,\qquad z_k\in\{0,1\}
(\mu-g_k)^\top w\le M_k(1-z_k)\qquad\forall k
M_k=0.9\max\left(0,\max_i(\mu_i-g_{ki})\right)
```

Choosing one binary flag requires that tangent to cover the portfolio return.
The other constraints are inactive because the stock weights are nonnegative and sum
to at most 0.9. The model therefore represents an OR across tangents. The archived
covariance is positive definite and the minimum position constraints ensure nonzero
stock weights, so the exact Sharpe denominator is positive here.

## Reference directions and stopping rule

The initial reference set contains Model 1 and each of the 20 stock basis vectors.
Each refinement retains all prior tangents. It adds the incumbent optimum and three
interpolated directions 25%, 50% and 75% of the way toward Model 1. These directions
sample the region between the feasible incumbent and the high-return baseline.
A reference only supplies tangent coefficients and can itself violate portfolio constraints.
If the initial MILP is infeasible, equal-weight four-stock baskets from the
lowest-return and highest-volatility names supply two recovery directions.
The refinement stops after two rounds or when incremental profit is under $1.

## Approximation quality

Absolute error is the magnitude of the exact minus approximated standard deviation.
Relative error divides it by exact standard deviation. Runtimes measure solver calls.

```latex
e_{\mathrm{abs}}=|\sigma_p-\widehat{\sigma}_p|,\qquad
e_{\mathrm{rel}}=e_{\mathrm{abs}}/\sigma_p
\Delta Z=Z_1-Z_2,\qquad \Delta Z_{\%}=100\,(Z_1-Z_2)/Z_1
```

| Stage | References | Profit USD | Exact Sharpe | Exact SD | Approx. SD | Abs. error | Rel. error | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    selected_table = "\n".join(
        f"| {ticker} | {row.shares:.6f} | {row.investment_amount:,.2f} | "
        f"{row.portfolio_weight:.4%} | {row.expected_annual_profit:,.2f} |"
        for ticker, row in selected.iterrows()
    )
    report += table + f"""

{stop}

## Recommended portfolio

| Ticker | Shares | Investment USD | Weight | Expected annual profit USD |
| --- | ---: | ---: | ---: | ---: |
{selected_table}

Cash is ${summary['cash']:,.2f}. Expected annual profit is
${summary['expected_annual_profit']:,.2f} and expected annual return is
{summary['expected_annual_return']:.6%}. Exact variance is
{summary['annual_variance']:.10f} and exact volatility is
{summary['annual_standard_deviation']:.6%}. Exact Sharpe is
{summary['sharpe_zero_risk_free_rate']:.10f}. The absolute tolerance for the
exact Sharpe limit is {SHARPE_TOL:g}.

Model 1 maximizes profit across the baseline feasible set. Its allocation exceeds
the Sharpe bound. The added requirement changes which allocations are feasible,
and the optimizer balances expected return against covariance-based volatility.
Because both scale proportionally with total stock exposure for a fixed stock mix,
shifting the same mix into cash alone cannot fix an excessive Sharpe ratio. The
change in profit relative to Model 1 is a reduction of ${reduction:,.2f}
({reduction_pct:.6%}). The comparison CSV records dollar allocations and metrics.

The reported optimum is for the final finite-tangent MILP. Some portfolios satisfying
the exact Sharpe bound may lie outside the approximated feasible set. Local approximation
accuracy does not establish global optimality for the original nonlinear problem.
"""
    (output / "model2_report.md").write_text(report, encoding="utf-8")
    lines = ["# Model 2 solver report", "", f"SciPy {scipy.__version__} MILP with HiGHS.", "",
             "Requested relative MIP gap is zero.", ""]
    for label, row in analysis.iterrows():
        lines.append(f"- {label} — status {row.solver_status}; MIP gap {row.mip_gap}; "
                     f"{row.solver_seconds:.4f} seconds. {row.solver_message} "
                     f"Minimized objective {row.minimized_objective}, dual bound {row.dual_bound}.")
    (output / "solver_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    output = ROOT / "outputs/preliminary_model2"
    output.mkdir(parents=True, exist_ok=True)
    baseline = ROOT / "outputs/baseline"
    stocks, covariance = load_inputs(ROOT / "data/processed")
    means = stocks["expected_annual_return"].to_numpy()
    matrix = covariance.to_numpy()
    base_portfolio = pd.read_csv(baseline / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
    base_summary = pd.read_csv(baseline / "portfolio_summary.csv").iloc[0].to_dict()
    base_weights = base_portfolio["portfolio_weight"].to_numpy()
    references = np.vstack([base_weights, np.eye(len(stocks))])
    labels = ["model1", *stocks.index.tolist()]
    stages = []

    def run_stage(name):
        tangents = tangent_coefficients(matrix, references)
        result, elapsed = solve_model2(means, tangents)
        record = {"stage": name, "reference_count": len(references),
                  "solver_status": result.status, "solver_message": result.message,
                  "mip_gap": result.get("mip_gap"), "solver_seconds": elapsed,
                  "minimized_objective": result.get("fun"), "dual_bound": result.get("mip_dual_bound")}
        stages.append(record)
        if result.status == 2:
            return None
        if not result.success or result.status != 0:
            raise RuntimeError(f"{name}: {result.message}")
        portfolio, summary, checks, active = assess(stocks, covariance, tangents, result)
        if not checks["passed"].all():
            raise RuntimeError(f"{name} failed checks: {checks.loc[~checks['passed'], 'check'].tolist()}")
        record.update(summary, active_reference=labels[active], stock_allocations_usd=allocations(portfolio))
        return portfolio, summary, checks

    try:
        solution = run_stage("initial")
        if solution is None:
            recovery = np.zeros((2, len(stocks)))
            recovery[0, np.argsort(means)[:4]] = .25
            recovery[1, np.argsort(-np.diag(matrix))[:4]] = .25
            references = np.vstack([references, recovery])
            labels.extend(["low_return_basket", "high_volatility_basket"])
            solution = run_stage("recovery")
        if solution is None:
            raise RuntimeError("Initial and recovery tangents produced infeasible MILPs")
        stop = f"Stopped after the planned limit of {MAX_REFINEMENTS} refinement rounds."
        for iteration in range(1, MAX_REFINEMENTS + 1):
            previous, prior_summary, _ = solution
            anchor = previous["portfolio_weight"].to_numpy()
            blend_fractions = [0, .25, .5, .75]
            references = np.vstack([references, [(1 - t) * anchor + t * base_weights for t in blend_fractions]])
            labels.extend(f"round_{iteration}_blend_{t:g}" for t in blend_fractions)
            solution = run_stage(f"refined_{iteration}")
            if solution is None:
                raise RuntimeError("Adding tangents unexpectedly made the MILP infeasible")
            improvement = solution[1]["expected_annual_profit"] - prior_summary["expected_annual_profit"]
            if improvement < -DOLLAR_TOL:
                raise RuntimeError("Nested tangent sets produced a lower objective")
            if improvement < IMPROVEMENT_THRESHOLD:
                stop = f"Stopped after round {iteration}. Incremental profit was under ${IMPROVEMENT_THRESHOLD:.2f}."
                break
    finally:
        pd.DataFrame(stages).to_csv(output / "approximation_analysis.csv", index=False)

    portfolio, summary, checks = solution
    selected = holdings(portfolio)[SELECTED_COLUMNS]
    reduction = base_summary["expected_annual_profit"] - summary["expected_annual_profit"]
    if reduction < -DOLLAR_TOL:
        raise RuntimeError("Model 2 exceeded the unconstrained baseline objective")
    reduction_pct = reduction / base_summary["expected_annual_profit"]
    comparison = []
    for model, frame, metrics in [("model1", base_portfolio, base_summary), ("model2", portfolio, summary)]:
        comparison.append({
            "model": model, "selected_stocks": ",".join(holdings(frame).index),
            "stock_allocations_usd": allocations(frame), **{key: metrics[key] for key in (
                "selected_stock_count", "stock_investment", "cash", "expected_annual_profit",
                "expected_annual_return", "annual_variance", "annual_standard_deviation",
                "sharpe_zero_risk_free_rate", "post_solve_sharpe_compliance",
            )}, "profit_reduction_usd": reduction if model == "model2" else 0,
            "relative_profit_reduction": reduction_pct if model == "model2" else 0,
        })
    portfolio.to_csv(output / "portfolio_all_stocks.csv")
    selected.to_csv(output / "selected_portfolio.csv")
    pd.DataFrame([summary]).to_csv(output / "portfolio_summary.csv", index=False)
    checks.to_csv(output / "constraint_validation.csv", index=False)
    pd.DataFrame(comparison).to_csv(output / "model_comparison.csv", index=False)
    write_reports(output, pd.DataFrame(stages).set_index("stage"), summary,
                  reduction, reduction_pct, stop, selected)
    print(f"Verified Model 2 profit ${summary['expected_annual_profit']:,.2f}; exact Sharpe "
          f"{summary['sharpe_zero_risk_free_rate']:.9f}.")


if __name__ == "__main__":
    main()
