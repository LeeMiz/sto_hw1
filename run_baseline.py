"""Solve and independently verify Model 1 using the existing processed CSVs."""

from pathlib import Path

import pandas as pd
import scipy

from src.baseline_model import (
    CAPITAL, check_solution, evaluate, independent_allocations, load_inputs, solve,
)

ROOT = Path(__file__).resolve().parent


def write_model_report(path, selected, summary, candidates, allocation_difference):
    risk_ratio = summary["assignment_risk_ratio"]
    sharpe = summary["sharpe_zero_risk_free_rate"]
    risk_display = f"{risk_ratio:.6f}" if risk_ratio is not None else "undefined"
    sharpe_display = f"{sharpe:.6f}" if sharpe is not None else "undefined (zero or near-zero volatility)"
    allocation_table = "\n".join(
        f"| {ticker} | {row.shares:,.6f} | ${row.investment_amount:,.2f} | "
        f"{row.portfolio_weight:.2%} | ${row.expected_annual_profit:,.2f} |"
        for ticker, row in selected.iterrows()
    )
    cardinality_table = "\n".join(f"| {count} | ${profit:,.2f} |"
                                  for count, (profit, _) in candidates.items())
    path.write_text(f"""# Model 1 baseline linear optimization

## Formulation

`x_i` is the continuous nonnegative share quantity, `y_i` is the binary selection flag,
and `C` is cash. Fractional shares are allowed. The baseline excludes requirements B, F, G and H.
Risk is assessed after solving. The model uses cash and long stock positions funded by initial capital.

```text
maximize sum(p_i * x_i * mu_i)
subject to sum(p_i * x_i) + C = 1,000,000
           4 <= sum(y_i) <= 8
           120,000 * y_i <= p_i * x_i <= 500,000 * y_i
           C >= 100,000
           x_i >= 0, y_i binary
```

Weights use initial capital of ${CAPITAL:,}, including cash. Cash has zero return,
variance and covariance. The published Dow Jones weights only identify the input
universe. SciPy minimizes the negative dollar-profit objective.

## Optimal allocation

| Ticker | Shares | Investment | Weight | Expected annual profit |
| --- | ---: | ---: | ---: | ---: |
{allocation_table}

- Selected stocks — {summary['selected_stock_count']}.
- Stock investment — ${summary['stock_investment']:,.2f}.
- Cash — ${summary['cash']:,.2f} ({summary['cash_weight']:.2%}).
- Expected annual profit — ${summary['expected_annual_profit']:,.2f}.
- Expected annual portfolio return — {summary['expected_annual_return']:.6%}.
- Annual variance — {summary['annual_variance']:.10f}.
- Annual standard deviation — {summary['annual_standard_deviation']:.6%}.

## Independent optimality check

For any fixed number of selected stocks, moving an allocation from a lower-return
stock to an unselected higher-return stock preserves feasibility and increases
profit. Select the top expected returns for each feasible cardinality, give each
the 12% minimum, then put incremental dollars into the highest positive return
with remaining capacity. The gain from any extra dollar is its stock's expected
return, so an exchange from a lower to a higher positive return improves profit.
Unspent cash earns zero. Eight stocks would require at least ${8 * 120_000:,},
which exceeds the ${900_000:,} stock budget. This follows from the original bounds.

| Selected stocks | Best expected annual profit |
| ---: | ---: |
{cardinality_table}

The MILP objective matches the best value in the table. The largest per-stock
dollar difference from the independent best allocation is ${allocation_difference:.8f}.
An objective match suffices in the event of tied optimal allocations.

## Post-solve risk assessment

The expected portfolio return is `mu_p = sum(w_i * mu_i)`. Variance is
`w.T @ covariance @ w` using ticker-aligned annual covariances. Standard deviation
is the square root of variance. The official assignment states `sigma_p / mu_p <= 1`.
The draft Word formulation instead states `mu_p / sigma_p <= 1`. Both ratios
are evaluated here for interpretation.

- Official ratio `sigma_p / mu_p` — {risk_display}.
- Official bound — **{summary['assignment_risk_constraint']}**.
- Conventional Sharpe ratio at a zero risk-free rate — {sharpe_display}.

For a nonpositive or near-zero expected return, the official ratio is marked
inapplicable for the risk-limit check. A negative denominator would otherwise
make the positive risk threshold vacuous. The conventional Sharpe ratio can be
negative with negative expected return. Zero or near-zero volatility makes it
undefined. Near-zero means within 1e-9 in decimal units. This convention affects
post-solve reporting only.
""", encoding="utf-8")


def main():
    output = ROOT / "outputs/baseline"
    output.mkdir(parents=True, exist_ok=True)
    solver_report = output / "solver_report.md"
    try:
        stocks, covariance = load_inputs(ROOT / "data/processed")
        result = solve(stocks)
        details = (
            f"# Model 1 solver report\n\n"
            f"- Backend — SciPy {scipy.__version__} `optimize.milp` using HiGHS.\n"
            f"- Status — {result.status}.\n- Success — {result.success}.\n"
            f"- Message — {result.message}\n"
            f"- Minimized negative profit — {result.get('fun')}.\n"
            f"- Dual bound for the minimization — {result.get('mip_dual_bound')}.\n"
            f"- Relative MIP gap — {result.get('mip_gap')}. Requested gap is zero.\n"
            f"- Branch-and-bound nodes — {result.get('mip_node_count')}.\n"
        )
        if not result.success or result.status != 0 or result.x is None:
            solver_report.write_text(details, encoding="utf-8")
            raise ValueError("Solver did not establish optimality")
        portfolio, summary = evaluate(stocks, covariance, result.x)
        candidates = independent_allocations(stocks["expected_annual_return"])
        checks = check_solution(portfolio, summary, covariance, result, candidates)
        checks.to_csv(output / "constraint_validation.csv", index=False)
        solver_report.write_text(
            details + f"- Passed validation checks — {checks['passed'].sum()} of {len(checks)}.\n",
            encoding="utf-8",
        )
        if not checks["passed"].all():
            raise ValueError("Baseline solution failed independent validation")
    except (ValueError, OSError, KeyError) as error:
        with solver_report.open("a", encoding="utf-8") as report:
            report.write(f"\nRun failed. {error}\n")
        raise SystemExit(str(error)) from error

    selected = portfolio.loc[portfolio["selection"] > 0.5, [
        "company_name", "purchase_price", "shares", "investment_amount", "portfolio_weight",
        "expected_annual_return", "expected_annual_profit",
    ]]
    _, independent = max(candidates.values(), key=lambda candidate: candidate[0])
    difference = float((portfolio["investment_amount"] - independent).abs().max())
    portfolio.to_csv(output / "portfolio_all_stocks.csv")
    selected.to_csv(output / "selected_portfolio.csv")
    pd.DataFrame([summary]).to_csv(output / "portfolio_summary.csv", index=False)
    write_model_report(output / "baseline_model_report.md", selected, summary, candidates, difference)
    print(f"Verified optimal Model 1 profit of ${summary['expected_annual_profit']:,.2f}.")


if __name__ == "__main__":
    main()
