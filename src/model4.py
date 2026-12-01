"""Exact Sharpe MIQCP with optional borrowing and independent validation."""

from math import fsum, sqrt
from time import perf_counter

import numpy as np
import pandas as pd
from pyscipopt import Model, quicksum

from .baseline_model import CAPITAL, MAX_INVESTMENT, MAX_STOCKS, MIN_CASH, MIN_INVESTMENT, MIN_STOCKS
from .model3 import DOLLAR_TOL, GAP_TARGET, SHARPE_TOL, TIME_LIMIT, validate_inputs

MAX_LOAN = 500_000
INTEREST_RATE = .05


def net_return_lower_bound(stocks, covariance):
    validate_inputs(stocks, covariance)
    bound = (stocks["expected_annual_return"].min() * MIN_STOCKS * MIN_INVESTMENT
             - INTEREST_RATE * MAX_LOAN) / CAPITAL
    if bound < 0:
        raise ValueError("Nonnegative net expected return could not be established for exact squaring")
    return bound


def validate_portfolio(stocks, covariance, shares, flags, cash, loan, objective):
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    amounts = shares * prices
    weights = amounts / CAPITAL
    profits = amounts * means
    invested = fsum(amounts)
    gross = fsum(profits)
    interest = INTEREST_RATE * loan
    net = gross - interest
    net_return = net / CAPITAL
    matrix = covariance.to_numpy()
    variance = fsum(wi * cij * wj for wi, row in zip(weights, matrix) for cij, wj in zip(row, weights))
    volatility = sqrt(max(0, variance))
    sharpe = net_return / volatility if volatility > 0 else np.inf
    count = int(np.count_nonzero(flags > .5))
    is_compliant = sharpe <= 1 + SHARPE_TOL
    budget_residual = invested + cash - CAPITAL - loan
    flag_error = max(np.minimum(abs(flags), abs(flags - 1)))
    lower_slack = min(amounts - MIN_INVESTMENT * flags)
    upper_slack = min(MAX_INVESTMENT * flags - amounts)
    checks = [
        ("budget_residual_usd", budget_residual, abs(budget_residual) <= DOLLAR_TOL),
        ("cash_usd", cash, cash >= MIN_CASH - DOLLAR_TOL),
        ("loan_usd", loan, -DOLLAR_TOL <= loan <= MAX_LOAN + DOLLAR_TOL),
        ("annual_interest_usd", interest, abs(interest - loan / 20) <= DOLLAR_TOL),
        ("selected_stock_count", count, MIN_STOCKS <= count <= MAX_STOCKS),
        ("minimum_shares", min(shares), min(shares) >= -1e-8),
        ("binary_selection_error", flag_error, flag_error <= 1e-8),
        ("selection_matches_holdings", count, np.array_equal(flags > .5, amounts > DOLLAR_TOL)),
        ("minimum_position_slack_usd", lower_slack, lower_slack >= -DOLLAR_TOL),
        ("maximum_position_slack_usd", upper_slack, upper_slack >= -DOLLAR_TOL),
        ("gross_profit_recalculation_usd", gross, abs(gross - CAPITAL * (means @ weights)) <= DOLLAR_TOL),
        ("net_objective_residual_usd", net - objective, abs(net - objective) <= DOLLAR_TOL),
        ("net_return_recalculation", net_return, abs(net_return - (means @ weights - interest / CAPITAL)) <= 1e-10),
        ("nonnegative_net_return", net_return, net_return >= 0),
        ("variance_recalculation", variance, abs(variance - weights @ matrix @ weights) <= 1e-10),
        ("positive_standard_deviation", volatility, volatility > 0),
        ("exact_sharpe_limit", sharpe, is_compliant),
    ]
    portfolio = stocks.drop(columns="annual_standard_deviation").assign(
        shares=shares, selection=flags, investment_amount=amounts, portfolio_weight=weights,
        expected_annual_profit=profits,
    )
    summary = {
        "selected_stock_count": count, "stock_investment": invested, "cash": cash,
        "cash_weight": cash / CAPITAL, "loan": loan, "annual_interest_cost": interest,
        "expected_annual_gross_profit": gross, "expected_annual_net_profit": net,
        "expected_annual_return": net_return, "annual_variance": variance,
        "annual_standard_deviation": volatility, "sharpe_zero_risk_free_rate": sharpe,
        "post_solve_sharpe_compliance": "satisfied" if is_compliant else "violated",
    }
    return portfolio, summary, pd.DataFrame(checks, columns=["check", "observed", "passed"])


def solve(stocks, covariance, warm_portfolio, warm_summary):
    lower = net_return_lower_bound(stocks, covariance)
    means = stocks["expected_annual_return"].to_numpy()
    matrix = covariance.to_numpy()
    prices = stocks["purchase_price"].to_numpy()
    n = len(stocks)
    # From sum(w) <= (B - minimum cash + L) / B and mu_max >= mu_i.
    upper = ((1 - MIN_CASH / CAPITAL) * max(means)
             + MAX_LOAN / CAPITAL * max(0, max(means) - INTEREST_RATE))
    model = Model("Model4_exact_sharpe_with_loan")
    model.setRealParam("limits/time", TIME_LIMIT)
    model.setRealParam("limits/gap", GAP_TARGET)
    model.setRealParam("numerics/feastol", 1e-9)
    model.setIntParam("display/verblevel", 3)
    w = [model.addVar(f"w_{ticker}", ub=MAX_INVESTMENT / CAPITAL) for ticker in stocks.index]
    y = [model.addVar(f"y_{ticker}", vtype="B") for ticker in stocks.index]
    cash = model.addVar("cash_weight", lb=MIN_CASH / CAPITAL, ub=1 + MAX_LOAN / CAPITAL)
    loan = model.addVar("loan_weight", ub=MAX_LOAN / CAPITAL)
    net = model.addVar("net_return", lb=lower, ub=upper)
    model.addCons(quicksum(w) + cash == 1 + loan, name="budget")
    model.addCons(quicksum(y) >= MIN_STOCKS, name="min_stocks")
    model.addCons(quicksum(y) <= MAX_STOCKS, name="max_stocks")
    for wi, yi in zip(w, y):
        model.addCons(wi >= MIN_INVESTMENT / CAPITAL * yi)
        model.addCons(wi <= MAX_INVESTMENT / CAPITAL * yi)
    model.addCons(net == quicksum(mi * wi for mi, wi in zip(means, w)) - INTEREST_RATE * loan)
    variance = quicksum((1 if i == j else 2) * matrix[i, j] * w[i] * w[j]
                        for i in range(n) for j in range(i, n))
    model.addCons(net * net <= variance, name="exact_squared_sharpe")
    model.setObjective(net, "maximize")
    warm = model.createSol()
    for i, (wi, yi) in enumerate(zip(w, y)):
        model.setSolVal(warm, wi, float(warm_portfolio["portfolio_weight"].iloc[i]))
        model.setSolVal(warm, yi, float(warm_portfolio["selection"].iloc[i] > .5))
    model.setSolVal(warm, cash, warm_summary["cash"] / CAPITAL)
    model.setSolVal(warm, loan, 0)
    model.setSolVal(warm, net, warm_summary["expected_annual_return"])
    warm_stored = model.addSol(warm)
    start = perf_counter()
    model.optimize()
    elapsed = perf_counter() - start
    dual = model.getDualbound()
    diagnostics = {
        "solver_status": str(model.getStatus()), "solver_seconds": elapsed, "solver_nodes": model.getNNodes(),
        "solver_gap": model.getGap(), "warm_start_stored": warm_stored,
        "initial_upper_bound_usd": CAPITAL * upper,
        "scip_upper_bound_usd": None if not np.isfinite(dual) or model.isInfinity(abs(dual)) else CAPITAL * dual,
        "net_return_lower_bound": lower,
    }
    candidates = []
    for sol in model.getSols():
        shares = np.array([model.getSolVal(sol, wi) for wi in w]) * CAPITAL / prices
        flags = np.array([model.getSolVal(sol, yi) for yi in y])
        candidates.append(validate_portfolio(
            stocks, covariance, shares, flags, CAPITAL * model.getSolVal(sol, cash),
            CAPITAL * model.getSolVal(sol, loan), CAPITAL * model.getSolVal(sol, net),
        ))
    return diagnostics, candidates
