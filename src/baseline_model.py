"""Model 1 with fractional, long-only shares and binary stock selection."""

from math import fsum, sqrt

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .validation import validate_covariance

CAPITAL = 1_000_000
MIN_CASH = 100_000
MIN_STOCKS, MAX_STOCKS = 4, 8
MIN_INVESTMENT, MAX_INVESTMENT = 120_000, 500_000
DOLLAR_TOL = 1e-5
NUMERIC_TOL = 1e-9


def load_inputs(directory):
    stocks = pd.read_csv(directory / "stock_parameters.csv", index_col="ticker")
    if not stocks.index.is_unique or stocks.index.hasnans:
        raise ValueError("Missing or duplicate stock tickers")
    stocks = stocks.loc[stocks["eligibility"] == "eligible", [
        "company_name", "purchase_price", "expected_annual_return", "annual_standard_deviation"
    ]]
    values = stocks.iloc[:, 1:].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (stocks["purchase_price"] <= 0).any():
        raise ValueError("Invalid price, expected return or volatility")
    if (stocks["annual_standard_deviation"] < 0).any():
        raise ValueError("Negative annual standard deviation")
    covariance = pd.read_csv(directory / "covariance_matrix.csv", index_col="ticker")
    tickers = stocks.index.tolist()
    for axis in (covariance.index, covariance.columns):
        if not axis.is_unique or set(axis) != set(tickers):
            raise ValueError("Covariance tickers must uniquely match all eligible stocks")
    covariance = covariance.loc[tickers, tickers]
    validate_covariance(covariance, tickers, stocks["annual_standard_deviation"])
    return stocks, covariance


def solve(stocks):
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    n = len(stocks)
    # Variable order is [shares, selection flags, cash].
    budget = np.r_[prices, np.zeros(n), 1]
    cardinality = np.r_[np.zeros(n), np.ones(n), 0]
    investments = np.diag(prices)
    cash_column = np.zeros((n, 1))
    minimum = np.hstack([investments, -MIN_INVESTMENT * np.eye(n), cash_column])
    maximum = np.hstack([investments, -MAX_INVESTMENT * np.eye(n), cash_column])
    return milp(
        c=np.r_[-prices * means, np.zeros(n + 1)],
        integrality=np.r_[np.zeros(n), np.ones(n), 0],
        bounds=Bounds(np.r_[np.zeros(2 * n), MIN_CASH], np.r_[np.full(n, np.inf), np.ones(n), np.inf]),
        constraints=[
            LinearConstraint(budget, CAPITAL, CAPITAL),
            LinearConstraint(cardinality, MIN_STOCKS, MAX_STOCKS),
            LinearConstraint(minimum, 0, np.inf),
            LinearConstraint(maximum, -np.inf, 0),
        ],
        options={"mip_rel_gap": 0.0},
    )


def independent_allocations(means):
    """Find a best allocation for each feasible cardinality without a solver."""
    ranked = means.sort_index().sort_values(ascending=False, kind="stable")
    stock_budget = CAPITAL - MIN_CASH
    candidates = {}
    for count in range(MIN_STOCKS, min(MAX_STOCKS, len(means), stock_budget // MIN_INVESTMENT) + 1):
        chosen = ranked.iloc[:count]
        allocation = pd.Series(0.0, index=means.index)
        allocation.loc[chosen.index] = MIN_INVESTMENT
        available = stock_budget - count * MIN_INVESTMENT
        for ticker in chosen[chosen > 0].index:
            extra = min(available, MAX_INVESTMENT - MIN_INVESTMENT)
            allocation.loc[ticker] += extra
            available -= extra
        profit = fsum(allocation * means)
        candidates[count] = (profit, allocation)
    return candidates


def evaluate(stocks, covariance, solution):
    shares, selected = np.split(solution[:-1], 2)
    cash = float(solution[-1])
    portfolio = stocks.drop(columns="annual_standard_deviation").assign(shares=shares, selection=selected)
    portfolio["investment_amount"] = portfolio["purchase_price"] * shares
    portfolio["portfolio_weight"] = portfolio["investment_amount"] / CAPITAL
    portfolio["expected_annual_profit"] = portfolio["investment_amount"] * portfolio["expected_annual_return"]
    weights = portfolio["portfolio_weight"].to_numpy()
    expected_return = float(weights @ portfolio["expected_annual_return"].to_numpy())
    variance = float(weights @ covariance.to_numpy() @ weights)
    if variance < -1e-10:
        raise ValueError(f"Invalid portfolio variance {variance}")
    volatility = sqrt(max(0.0, variance))
    sharpe = expected_return / volatility if volatility > NUMERIC_TOL else None
    summary = {
        "selected_stock_count": int(np.count_nonzero(selected > 0.5)),
        "stock_investment": float(portfolio["investment_amount"].sum()),
        "cash": cash, "cash_weight": cash / CAPITAL,
        "expected_annual_profit": float(portfolio["expected_annual_profit"].sum()),
        "expected_annual_return": expected_return,
        "annual_variance": variance, "annual_standard_deviation": volatility,
        "sharpe_zero_risk_free_rate": sharpe,
        "post_solve_sharpe_compliance": (
            "undefined_zero_or_near_zero_volatility" if sharpe is None
            else "satisfied" if sharpe <= 1 else "violated"
        ),
    }
    return portfolio, summary


def check_solution(portfolio, summary, covariance, result, candidates):
    investments = portfolio["investment_amount"]
    flags = portfolio["selection"].to_numpy()
    weights = portfolio["portfolio_weight"].to_numpy()
    profit = fsum(investments * portfolio["expected_annual_return"])
    variance = fsum(wi * wj * cov for wi, row in zip(weights, covariance.to_numpy())
                    for wj, cov in zip(weights, row))
    volatility = sqrt(max(0.0, variance))
    expected_return = profit / CAPITAL
    best_profit = max(candidate[0] for candidate in candidates.values())
    solver_count = summary["selected_stock_count"]
    gap = abs(profit - best_profit)
    feasibility = [
        ("solver_status", result.status, "0 and success", result.status == 0 and result.success),
        ("optimality_gap", result.mip_gap, f"<= {NUMERIC_TOL}", result.mip_gap <= NUMERIC_TOL),
        ("budget", abs(fsum(investments) + summary["cash"] - CAPITAL), f"<= {DOLLAR_TOL} USD", None),
        ("min_cash", summary["cash"], f">= {MIN_CASH} USD", summary["cash"] >= MIN_CASH - DOLLAR_TOL),
        ("cardinality", solver_count, f"{MIN_STOCKS} to {MAX_STOCKS}", MIN_STOCKS <= solver_count <= MAX_STOCKS),
        ("binary_flags", np.max(np.minimum(abs(flags), abs(flags - 1))), f"<= {NUMERIC_TOL}",
         np.all(np.minimum(abs(flags), abs(flags - 1)) <= NUMERIC_TOL)),
        ("weight_sum", abs(fsum(weights) + summary["cash_weight"] - 1), f"<= {NUMERIC_TOL}",
         abs(fsum(weights) + summary["cash_weight"] - 1) <= NUMERIC_TOL),
        ("selection_matches_investment", int(np.count_nonzero((flags > 0.5) != (investments > DOLLAR_TOL))),
         "0 mismatches", np.array_equal(flags > 0.5, investments > DOLLAR_TOL)),
        ("nonnegative_shares", portfolio["shares"].min(), ">= 0 within numerical tolerance",
         portfolio["shares"].min() >= -NUMERIC_TOL),
        ("stock_lower_bounds", max(0.0, float((MIN_INVESTMENT * flags - investments).max())),
         f"<= {DOLLAR_TOL} USD violation", None),
        ("stock_upper_bounds", max(0.0, float((investments - MAX_INVESTMENT * flags).max())),
         f"<= {DOLLAR_TOL} USD violation", None),
        ("objective_recalculation", abs(profit + result.fun), f"<= {DOLLAR_TOL} USD", None),
        ("independent_global_objective", gap, f"<= {DOLLAR_TOL} USD", None),
        ("expected_return_recalculation", abs(expected_return - summary["expected_annual_return"]),
         f"<= {NUMERIC_TOL}", abs(expected_return - summary["expected_annual_return"]) <= NUMERIC_TOL),
        ("variance_recalculation", abs(variance - summary["annual_variance"]),
         f"<= {NUMERIC_TOL}", abs(variance - summary["annual_variance"]) <= NUMERIC_TOL),
        ("volatility_recalculation", abs(volatility - summary["annual_standard_deviation"]),
         f"<= {NUMERIC_TOL}", abs(volatility - summary["annual_standard_deviation"]) <= NUMERIC_TOL),
    ]
    observed = summary["sharpe_zero_risk_free_rate"]
    target = expected_return / volatility if volatility > NUMERIC_TOL else None
    valid = (observed is None if target is None
             else observed is not None and abs(observed - target) <= NUMERIC_TOL)
    feasibility.append(("sharpe_zero_risk_free_rate_recalculation", observed,
                        "matches independent calculation", valid))
    expected_status = "undefined_zero_or_near_zero_volatility"
    if target is not None:
        expected_status = "satisfied" if target <= 1 else "violated"
    compliance = summary["post_solve_sharpe_compliance"]
    feasibility.append(("post_solve_sharpe_classification", compliance,
                        f"reports {expected_status}", compliance == expected_status))
    return pd.DataFrame(
        [(name, observed, rule, observed <= DOLLAR_TOL if passed is None else passed)
         for name, observed, rule, passed in feasibility],
        columns=["check", "observed", "criterion", "passed"],
    )
