"""Solve, refine and report the full Model 2 without changing baseline inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from src.baseline_model import load_inputs
from src.model2 import MIP_GAP, SHARPE_TOL, TIME_LIMIT, assess, solve_model2, tangent_coefficients

ROOT = Path(__file__).resolve().parent
MAX_REFINEMENTS = 2
MIN_PROFIT_GAIN = 1.0


def initial_references(baseline, preliminary, means, covariance):
    n = len(means)
    unit = np.eye(n)
    pairs = np.array([(i, j) for i in np.argsort(-means)[:3] for j in np.argsort(means)[:3] if i != j])
    mixed = unit[pairs[:, 0]] - unit[pairs[:, 1]]
    # Retain three top spreads and three additional spreads with the highest volatility.
    spread = mixed @ means
    variance = np.einsum("ij,jk,ik->i", mixed, covariance, mixed)
    top = np.argsort(-spread, kind="stable")[:3].tolist()
    volatile = [i for i in np.argsort(-variance, kind="stable") if i not in top][:3]
    return np.vstack([baseline, preliminary, unit, -unit, mixed[top + volatile]]), mixed[top[0]]


def holdings(frame):
    return frame.loc[frame["selection"] > .5]


def allocation_json(frame):
    return json.dumps(holdings(frame)["investment_amount"].to_dict())


def run_stages(stocks, covariance, baseline, preliminary):
    means = stocks["expected_annual_return"].to_numpy()
    prices = stocks["purchase_price"].to_numpy()
    matrix = covariance.to_numpy()
    references, spread = initial_references(baseline, preliminary, means, matrix)
    stages = []

    def run_stage(label):
        coefficients = tangent_coefficients(matrix, references)
        result, seconds = solve_model2(prices, means, coefficients)
        record = {
            "stage": label, "reference_count": len(references), "solver_status": result.status,
            "solver_message": result.message, "solver_seconds": seconds, "mip_gap": result.get("mip_gap"),
            "net_profit_upper_bound": (-result.mip_dual_bound if result.get("mip_dual_bound") is not None else None),
        }
        stages.append(record)
        # A limit with a validated incumbent is usable, with its reported gap.
        if result.status not in (0, 1, 2):
            raise RuntimeError(f"{label}: {result.message}")
        if result.x is None:
            return None
        portfolio, summary, checks = assess(stocks, covariance, coefficients, result)
        if not checks["passed"].all():
            raise RuntimeError(f"{label} failed: {checks.loc[~checks['passed'], 'check'].tolist()}")
        summary.update(solver_status=result.status, mip_gap=result.get("mip_gap"),
                       finite_milp_optimal=result.status == 0, reference_count=len(references))
        record.update(summary, stock_allocations_usd=allocation_json(portfolio))
        return portfolio, summary, checks

    result = run_stage("initial")
    if result is None:
        low = np.zeros_like(means)
        low[np.argsort(means)[:4]] = .25
        references = np.vstack([references, low, -low, low + .5 * spread])
        result = run_stage("recovery")
    if result is None:
        raise RuntimeError(f"No feasible incumbent from initial or recovery runs: {stages}")

    stop = f"Reached the cap of {MAX_REFINEMENTS} refinement rounds."
    for step in range(1, MAX_REFINEMENTS + 1):
        anchor = result[0]["portfolio_weight"].to_numpy()
        previous_profit = result[1]["expected_annual_net_profit"]
        # Scale the pair to the incumbent's gross exposure before blending.
        scaled_spread = spread * (abs(anchor).sum() / abs(spread).sum())
        proposed = [anchor, .75 * anchor + .25 * baseline,
                    .9 * anchor + .1 * scaled_spread, .75 * anchor + .25 * scaled_spread]
        # Positive rescalings produce the same tangent coefficients.
        directions = references / np.linalg.norm(references, axis=1)[:, None]
        added = []
        for candidate in proposed:
            if not np.linalg.norm(candidate):
                continue
            direction = candidate / np.linalg.norm(candidate)
            if not np.any(np.linalg.norm(directions - direction, axis=1) < 1e-10):
                added.append(candidate)
                directions = np.vstack([directions, direction])
        if not added:
            stop = "Stopped because the refinement proposed no new tangent directions."
            break
        references = np.vstack([references, added])
        refined = run_stage(f"refined_{step}")
        if refined is None or refined[1]["expected_annual_net_profit"] < previous_profit - .01:
            stop = "The refinement did not recover the previous incumbent within the solver limit."
            break
        result = refined
        if result[1]["expected_annual_net_profit"] - previous_profit < MIN_PROFIT_GAIN:
            stop = f"Stopped after refinement {step} because the additional expected profit was under $1."
            break
    return result, pd.DataFrame(stages), stop


def compare(base_portfolio, base, portfolio, summary):
    keys = ["selected_stock_count", "cash", "expected_annual_return", "annual_variance",
            "annual_standard_deviation", "sharpe_zero_risk_free_rate", "post_solve_sharpe_compliance"]
    baseline_profit = base["expected_annual_profit"]
    change = summary["expected_annual_net_profit"] - baseline_profit
    return pd.DataFrame([
        {"model": "model1", "stock_allocations_usd": allocation_json(base_portfolio),
         **{key: base[key] for key in keys}, "loan": 0, "annual_interest_cost": 0,
         "gross_stock_exposure": base["stock_investment"], "net_stock_exposure": base["stock_investment"],
         "expected_annual_gross_profit": baseline_profit, "expected_annual_net_profit": baseline_profit,
         "net_profit_change_usd": 0, "relative_net_profit_change": 0},
        {"model": "model2", "stock_allocations_usd": allocation_json(portfolio),
         **{key: summary[key] for key in keys + ["loan", "annual_interest_cost", "gross_stock_exposure",
                                                "net_stock_exposure", "expected_annual_gross_profit",
                                                "expected_annual_net_profit"]},
         "net_profit_change_usd": change, "relative_net_profit_change": change / baseline_profit},
    ])


def write_reports(output, analysis, summary, comparison, checks, stop):
    solver = [
        "# Revised Model 2 solver report", "",
        f"SciPy {scipy.__version__} MILP with HiGHS. Requested relative gap {MIP_GAP:g}. "
        f"Time limit per solve {TIME_LIMIT} seconds.", "",
    ]
    for row in analysis.itertuples():
        solver.append(f"- {row.stage} — {row.reference_count} directions, status {row.solver_status}, "
                      f"gap {row.mip_gap}, {row.solver_seconds:.3f} s. {row.solver_message} "
                      f"Net-profit upper bound {row.net_profit_upper_bound}.")
    solver.extend(["", stop, f"Final validation checks passed: {checks.passed.sum()} of {len(checks)}."])
    (output / "solver_report.md").write_text("\n".join(solver) + "\n", encoding="utf-8")

    text = r"""# Revised Model 2 with integer shares, loans and short sales

This is the full assignment MILP. The prior long-only approximation is archived
under `outputs/preliminary_model2/`. Model 1 uses its original formulation and results.

## Formulation in LaTeX

Here (B) is $1,000,000, (p_i) is the January opening purchase price, and
(x_i^+,x_i^-) are nonnegative integer long and short shares. The binary
flags (y_i^+,y_i^-) select direction. Cash (C) and loan (L) are continuous.

```latex
w_i=p_i(x_i^+-x_i^-)/B,\qquad \lambda=L/B
\max Z=B(\mu^\top w-0.05\lambda)
\sum_i p_i x_i^+ + C=B+L+\sum_i p_i x_i^-
C\ge100000,\qquad 0\le L\le500000
0.12By_i^\pm\le p_ix_i^\pm\le0.50By_i^\pm
y_i^++y_i^-\le1,\qquad 4\le\sum_i(y_i^++y_i^-)\le8
\mu_p=\mu^\top w-0.05\lambda,\qquad \sigma_p^2=w^\top\Sigma w
S_p=\mu_p/\sigma_p\le1
```

Short proceeds are available for reinvestment or cash. Position bounds apply to
absolute dollar positions relative to initial capital. Cash and loan interest are
deterministic. There are no additional collateral, gross-exposure, or fee rules.
Gross expected profit includes returns on the signed positions before loan interest.
Gross exposure sums absolute positions. Net exposure sums signed positions.
Weight bounds are implemented with equivalent integer share bounds using cents.

## Tangents and Big-M

```latex
g_k=\frac{\Sigma r_k}{\sqrt{r_k^\top\Sigma r_k}},\qquad
\widehat{\sigma}_p=\max_k g_k^\top w\le\sigma_p
\sum_k z_k=1,\quad z_k\in\{0,1\},\qquad
(\mu-g_k)^\top w-0.05\lambda\le M_k(1-z_k)
a_k=\mu-g_k
M_k=\min_{t\in\{0,0.05\}}\left[
0.5\sum_{j=1}^{8}|a_k-t\mathbf 1|_{(j)}+
0.5\max(0,t-0.05)+0.9t\right]
```

The sorted magnitudes `|v|_(j)` are in descending order. To bound the inactive
row, subtract (t) from each stock coefficient and add back
((t-0.05)\lambda+t(\sum_i w_i-\lambda)).
The first term of Big-M covers at most eight signed positions with absolute
weight at most 0.5. The other terms use the loan limit and
(\sum_i w_i-\lambda\le0.9), which follows from the cash minimum and budget.

Cauchy–Schwarz gives the tangent lower bound for any signed weights. One selected
tangent must cover net expected return. Every portfolio satisfying this approximate
constraint therefore satisfies the exact Sharpe bound in exact arithmetic.
The exact covariance may accept portfolios that the finite set excludes.

The initial set includes Model 1, the preliminary optimum, both directions for
each stock, and six pairs of high-return longs and low-return shorts. Three
pairs maximize estimated spreads within the nine candidates. The other three
prefer higher covariance-based pair volatility. Refinement retains every existing
tangent and adds the incumbent and nearby blends with the baseline and a spread
direction, omitting duplicate directions.

## Results
"""
    text += f"""
Expected annual gross profit is ${summary['expected_annual_gross_profit']:,.2f}.
Annual loan interest is ${summary['annual_interest_cost']:,.2f}, leaving expected
annual net profit of ${summary['expected_annual_net_profit']:,.2f}. Cash is
${summary['cash']:,.2f} and loan principal is ${summary['loan']:,.2f}.
Gross and net stock exposures are ${summary['gross_stock_exposure']:,.2f}
and ${summary['net_stock_exposure']:,.2f}.

Exact annual variance is {summary['annual_variance']:.10f}, exact standard
deviation is {summary['annual_standard_deviation']:.8%}, and Sharpe is
{summary['sharpe_zero_risk_free_rate']:.10f}. Exact Sharpe compliance is
**{summary['post_solve_sharpe_compliance']}** at an absolute ratio tolerance
of {SHARPE_TOL:g}. Approximate standard deviation is
{summary['approximated_annual_standard_deviation']:.8%}. Relative approximation
error is {summary['relative_approximation_error']:.8%}.

Net expected profit changed by ${comparison.iloc[1].net_profit_change_usd:,.2f}
({comparison.iloc[1].relative_net_profit_change:+.6%}) from Model 1. The two models
have different feasible sets because the full model adds funding and shorting
options while also requiring integer shares and the Sharpe bound.

{stop} Local approximation error measures accuracy at the chosen portfolio.
MILP optimality and any reported bound refer to the finite tangent set. They
provide no global optimality certificate for the exact nonlinear problem.
"""
    text += ("\n## Refinement results\n\n"
             "| Stage | Directions | Net profit USD | Exact Sharpe | Exact volatility | "
             "Approx. volatility | Relative error | Solve time s |\n"
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for row in analysis.itertuples():
        if pd.notna(row.expected_annual_net_profit):
            text += (
                f"| {row.stage} | {row.reference_count} | {row.expected_annual_net_profit:,.2f} | "
                f"{row.sharpe_zero_risk_free_rate:.8f} | {row.annual_standard_deviation:.6%} | "
                f"{row.approximated_annual_standard_deviation:.6%} | "
                f"{row.relative_approximation_error:.6%} | {row.solver_seconds:.3f} |\n"
            )
    (output / "model2_report.md").write_text(text, encoding="utf-8")


def main():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    baseline_dir = ROOT / "outputs/baseline"
    baseline = pd.read_csv(baseline_dir / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
    base_summary = pd.read_csv(baseline_dir / "portfolio_summary.csv").iloc[0]
    preliminary = pd.read_csv(ROOT / "outputs/preliminary_model2/portfolio_all_stocks.csv",
                              index_col="ticker").loc[stocks.index]
    (portfolio, summary, checks), analysis, stop = run_stages(
        stocks, covariance, baseline["portfolio_weight"].to_numpy(),
        preliminary["portfolio_weight"].to_numpy(),
    )
    output = ROOT / "outputs/model2"
    output.mkdir(parents=True, exist_ok=True)
    comparison = compare(baseline, base_summary, portfolio, summary)
    portfolio.to_csv(output / "portfolio_all_stocks.csv")
    holdings(portfolio).to_csv(output / "selected_portfolio.csv")
    pd.DataFrame([summary]).to_csv(output / "portfolio_summary.csv", index=False)
    checks.to_csv(output / "constraint_validation.csv", index=False)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    analysis.to_csv(output / "approximation_analysis.csv", index=False)
    write_reports(output, analysis, summary, comparison, checks, stop)
    print(f"Revised Model 2 net profit ${summary['expected_annual_net_profit']:,.2f}, "
          f"exact Sharpe {summary['sharpe_zero_risk_free_rate']:.9f}, MIP gap {summary['mip_gap']}.")


if __name__ == "__main__":
    main()
