"""Exact long-only Sharpe MIQCP and independent portfolio checks."""

from math import fsum, sqrt
from time import perf_counter

import numpy as np
import pandas as pd
from pyscipopt import Model, quicksum

from .baseline_model import CAPITAL, MAX_INVESTMENT, MAX_STOCKS, MIN_CASH, MIN_INVESTMENT, MIN_STOCKS, evaluate

SHARPE_TOL = 1e-8
DOLLAR_TOL = .01
GAP_TARGET = 1e-6
TIME_LIMIT = 300


def validate_inputs(stocks, covariance):
    """The squared risk inequality needs positive return and volatility."""
    if (stocks["expected_annual_return"] <= 0).any():
        raise ValueError("Positive estimated returns are required for the squared formulation")
    if np.linalg.eigvalsh(covariance.to_numpy())[0] <= 0:
        raise ValueError("Positive definite covariance is required for the Sharpe denominator")


def validate_portfolio(stocks, covariance, shares, flags, cash, reported_profit):
    portfolio, summary = evaluate(stocks, covariance, np.r_[shares, flags, cash])
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    dollars = prices * shares
    weights = dollars / CAPITAL
    profit = fsum(dollars * means)
    variance = fsum(wi * cij * wj for wi, row in zip(weights, covariance.to_numpy())
                    for cij, wj in zip(row, weights))
    volatility = sqrt(max(0, variance))
    sharpe = profit / CAPITAL / volatility if volatility > 0 else np.inf
    flag_error = np.max(np.minimum(abs(flags), abs(flags - 1)))
    count = int(np.count_nonzero(flags > .5))
    residual = fsum(dollars) + cash - CAPITAL
    lower_slack = min(dollars - MIN_INVESTMENT * flags)
    upper_slack = min(MAX_INVESTMENT * flags - dollars)
    checks = [
        ("budget_residual_usd", residual, abs(residual) <= DOLLAR_TOL),
        ("cash_usd", cash, cash >= MIN_CASH - DOLLAR_TOL),
        ("selected_stock_count", count, MIN_STOCKS <= count <= MAX_STOCKS),
        ("nonnegative_shares", min(shares), min(shares) >= -1e-8),
        ("binary_selection_error", flag_error, flag_error <= 1e-8),
        ("selection_matches_holdings", count, np.array_equal(flags > .5, dollars > DOLLAR_TOL)),
        ("minimum_position_slack_usd", lower_slack, lower_slack >= -DOLLAR_TOL),
        ("maximum_position_slack_usd", upper_slack, upper_slack >= -DOLLAR_TOL),
        ("objective_residual_usd", profit - reported_profit, abs(profit - reported_profit) <= DOLLAR_TOL),
        ("return_recalculation", profit / CAPITAL, abs(profit / CAPITAL - summary["expected_annual_return"]) <= 1e-10),
        ("variance_recalculation", variance, abs(variance - summary["annual_variance"]) <= 1e-10),
        ("volatility_recalculation", volatility, volatility > 0 and
         abs(volatility - summary["annual_standard_deviation"]) <= 1e-10),
        ("sharpe_recalculation", sharpe, summary["sharpe_zero_risk_free_rate"] is not None and
         abs(sharpe - summary["sharpe_zero_risk_free_rate"]) <= 1e-10),
        ("exact_sharpe_limit", sharpe, sharpe <= 1 + SHARPE_TOL),
    ]
    # Match the documented Model 3 tolerance in its output status.
    summary["post_solve_sharpe_compliance"] = "satisfied" if sharpe <= 1 + SHARPE_TOL else "violated"
    return portfolio, summary, pd.DataFrame(checks, columns=["check", "observed", "passed"])


def solve(stocks, covariance, warm_portfolio, warm_summary, baseline_upper):
    validate_inputs(stocks, covariance)
    n = len(stocks)
    means = stocks["expected_annual_return"].to_numpy()
    prices = stocks["purchase_price"].to_numpy()
    matrix = covariance.to_numpy()
    model = Model("Model3_exact_sharpe")
    model.setRealParam("limits/time", TIME_LIMIT)
    model.setRealParam("limits/gap", GAP_TARGET)
    model.setRealParam("numerics/feastol", 1e-9)
    model.setIntParam("display/verblevel", 3)

    weights = [model.addVar(f"w_{ticker}", lb=0, ub=MAX_INVESTMENT / CAPITAL)
               for ticker in stocks.index]
    flags = [model.addVar(f"y_{ticker}", vtype="B") for ticker in stocks.index]
    cash = model.addVar("cash_weight", lb=MIN_CASH / CAPITAL, ub=1)
    expected = model.addVar("expected_return", lb=0, ub=baseline_upper / CAPITAL)
    model.addCons(quicksum(weights) + cash == 1, name="budget")
    model.addCons(quicksum(flags) >= MIN_STOCKS, name="min_stocks")
    model.addCons(quicksum(flags) <= MAX_STOCKS, name="max_stocks")
    for w, y in zip(weights, flags):
        model.addCons(w >= MIN_INVESTMENT / CAPITAL * y)
        model.addCons(w <= MAX_INVESTMENT / CAPITAL * y)
    model.addCons(expected == quicksum(means[i] * weights[i] for i in range(n)), name="annual_return")
    variance = quicksum((1 if i == j else 2) * matrix[i, j] * weights[i] * weights[j]
                        for i in range(n) for j in range(i, n))
    model.addCons(expected * expected <= variance, name="exact_squared_sharpe")
    model.setObjective(expected, "maximize")

    warm = model.createSol()
    for i, (w, y) in enumerate(zip(weights, flags)):
        model.setSolVal(warm, w, float(warm_portfolio["investment_amount"].iloc[i] / CAPITAL))
        model.setSolVal(warm, y, float(warm_portfolio["selection"].iloc[i] > .5))
    model.setSolVal(warm, cash, warm_summary["cash"] / CAPITAL)
    model.setSolVal(warm, expected, warm_summary["expected_annual_return"])
    start_added = model.addSol(warm)
    started = perf_counter()
    model.optimize()
    seconds = perf_counter() - started
    upper = model.getDualbound() * CAPITAL
    if not np.isfinite(upper) or model.isInfinity(abs(upper / CAPITAL)):
        upper = baseline_upper
    diagnostics = {
        "solver_status": str(model.getStatus()), "solver_seconds": seconds,
        "solver_nodes": model.getNNodes(), "solver_gap": model.getGap(),
        "scip_dual_upper_bound": upper, "warm_start_stored": start_added,
    }
    candidates = []
    for sol in model.getSols():
        shares = np.array([model.getSolVal(sol, w) for w in weights]) * CAPITAL / prices
        selection = np.array([model.getSolVal(sol, y) for y in flags])
        candidate_cash = model.getSolVal(sol, cash) * CAPITAL
        profit = model.getSolVal(sol, expected) * CAPITAL
        candidates.append(validate_portfolio(stocks, covariance, shares, selection, candidate_cash, profit))
    return diagnostics, candidates
