"""Conservative Sharpe MILP over a finite set of covariance tangents."""

from math import fsum, sqrt
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .baseline_model import (
    CAPITAL, DOLLAR_TOL, MAX_INVESTMENT, MAX_STOCKS, MIN_CASH,
    MIN_INVESTMENT, MIN_STOCKS, NUMERIC_TOL, evaluate,
)

SHARPE_TOL = 1e-8
STOCK_BUDGET = 1 - MIN_CASH / CAPITAL


def tangent_coefficients(covariance, references):
    products = references @ covariance
    variances = np.einsum("ij,ij->i", products, references)
    if not np.isfinite(variances).all() or (variances <= 0).any():
        raise ValueError("Every tangent needs a positive finite reference variance")
    return products / np.sqrt(variances)[:, None]


def big_m(means, tangents):
    return STOCK_BUDGET * np.maximum(0, (means - tangents).max(axis=1))


def solve_model2(means, tangents):
    n, k = len(means), len(tangents)
    # Variables are stock weights, stock selection flags, cash weight and tangent flags.
    width = 2 * n + 1 + k
    constraints = np.zeros((2 + 2 * n + k + 1, width))
    constraints[0, :n] = 1
    constraints[0, 2 * n] = 1
    constraints[1, n:2 * n] = 1
    constraints[2:2 + n, :n] = np.eye(n)
    constraints[2:2 + n, n:2 * n] = -(MIN_INVESTMENT / CAPITAL) * np.eye(n)
    constraints[2 + n:2 + 2 * n, :n] = np.eye(n)
    constraints[2 + n:2 + 2 * n, n:2 * n] = -(MAX_INVESTMENT / CAPITAL) * np.eye(n)
    bounds_m = big_m(means, tangents)
    constraints[2 + 2 * n:-1, :n] = means - tangents
    constraints[2 + 2 * n:-1, -k:] = np.diag(bounds_m)
    constraints[-1, -k:] = 1
    lower = np.r_[1, MIN_STOCKS, np.zeros(n), np.full(n + k, -np.inf), 1]
    upper = np.r_[1, MAX_STOCKS, np.full(n, np.inf), np.zeros(n), bounds_m, 1]
    started = perf_counter()
    result = milp(
        c=np.r_[-CAPITAL * means, np.zeros(n + 1 + k)],
        integrality=np.r_[np.zeros(n), np.ones(n), 0, np.ones(k)],
        bounds=Bounds(np.r_[np.zeros(2 * n), MIN_CASH / CAPITAL, np.zeros(k)],
                      np.ones(width)),
        constraints=LinearConstraint(constraints, lower, upper),
        options={"mip_rel_gap": 0.0},
    )
    return result, perf_counter() - started


def assess(stocks, covariance, tangents, result):
    n = len(stocks)
    weights = result.x[:n]
    flags = result.x[n:2 * n]
    cash = result.x[2 * n] * CAPITAL
    tangent_flags = result.x[2 * n + 1:]
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    portfolio, summary = evaluate(stocks, covariance, np.r_[weights * CAPITAL / prices, flags, cash])
    dollars = portfolio["investment_amount"].to_numpy()
    profit = fsum(dollar * mean for dollar, mean in zip(dollars, means))
    expected_return = profit / CAPITAL
    matrix = covariance.to_numpy()
    variance = fsum(wi * cij * wj for wi, row in zip(weights, matrix) for cij, wj in zip(row, weights))
    volatility = sqrt(variance)
    sharpe = expected_return / volatility
    tangent_values = np.array([fsum(w * g for w, g in zip(weights, row)) for row in tangents])
    approximate = float(tangent_values.max())
    active = int(np.argmax(tangent_flags))
    gap = volatility - approximate
    exact_pass = sharpe <= 1 + SHARPE_TOL
    approximate_pass = expected_return <= approximate + NUMERIC_TOL
    summary.update({
        "approximated_annual_standard_deviation": approximate,
        "absolute_approximation_error": abs(gap),
        "relative_approximation_error": abs(gap) / volatility,
        "approximated_sharpe_constraint_satisfied": approximate_pass,
        "post_solve_sharpe_compliance": "satisfied" if exact_pass else "violated",
    })
    if abs(sharpe - summary["sharpe_zero_risk_free_rate"]) > NUMERIC_TOL:
        raise ValueError("Independent Sharpe calculation disagrees with shared portfolio evaluation")

    def binary(values):
        return np.all(np.minimum(abs(values), abs(values - 1)) <= NUMERIC_TOL)

    rows = [
        ("optimal_solver_status", result.status, result.success and result.status == 0),
        ("mip_gap", result.mip_gap, result.mip_gap <= NUMERIC_TOL),
        ("budget_residual_usd", fsum(dollars) + cash - CAPITAL,
         abs(fsum(dollars) + cash - CAPITAL) <= DOLLAR_TOL),
        ("minimum_cash_usd", cash, cash >= MIN_CASH - DOLLAR_TOL),
        ("stock_selection_binary", int(np.count_nonzero(flags > .5)), binary(flags)),
        ("stock_count", summary["selected_stock_count"],
         MIN_STOCKS <= summary["selected_stock_count"] <= MAX_STOCKS),
        ("selection_matches_position", int(np.count_nonzero(dollars > DOLLAR_TOL)),
         np.array_equal(flags > .5, dollars > DOLLAR_TOL)),
        ("minimum_shares", portfolio["shares"].min(), portfolio["shares"].min() >= -NUMERIC_TOL),
        ("investment_lower_bound_slack", (dollars - MIN_INVESTMENT * flags).min(),
         np.all(dollars >= MIN_INVESTMENT * flags - DOLLAR_TOL)),
        ("investment_upper_bound_slack", (MAX_INVESTMENT * flags - dollars).min(),
         np.all(dollars <= MAX_INVESTMENT * flags + DOLLAR_TOL)),
        ("objective_residual_usd", profit + result.fun, abs(profit + result.fun) <= DOLLAR_TOL),
        ("return_recalculation", expected_return,
         abs(expected_return - summary["expected_annual_return"]) <= NUMERIC_TOL),
        ("variance_recalculation", variance, abs(variance - summary["annual_variance"]) <= NUMERIC_TOL),
        ("volatility_recalculation", volatility,
         abs(volatility - summary["annual_standard_deviation"]) <= NUMERIC_TOL),
        ("exact_sharpe_recalculation", sharpe,
         abs(sharpe - summary["sharpe_zero_risk_free_rate"]) <= NUMERIC_TOL),
        ("exact_sharpe_limit", sharpe, exact_pass),
        ("one_binary_tangent_active", int(np.count_nonzero(tangent_flags > .5)),
         binary(tangent_flags) and np.count_nonzero(tangent_flags > .5) == 1),
        ("active_tangent_slack", tangent_values[active] - expected_return,
         tangent_values[active] >= expected_return - NUMERIC_TOL),
        ("big_m_rows", float(np.max(expected_return - tangent_values - big_m(means, tangents) * (1 - tangent_flags))),
         np.all(expected_return - tangent_values <= big_m(means, tangents) * (1 - tangent_flags) + NUMERIC_TOL)),
        ("maximum_tangent_slack", approximate - expected_return, approximate_pass),
        ("tangents_lower_bound", gap, gap >= -NUMERIC_TOL),
    ]
    return portfolio, summary, pd.DataFrame(rows, columns=["check", "observed", "passed"]), active
