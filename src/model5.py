"""Exact Model 5 MIQCP with nonnegative integer shares."""

from itertools import product
from math import sqrt
from time import perf_counter

import numpy as np
import pandas as pd
from pyscipopt import Model, quicksum

from .baseline_model import CAPITAL, MAX_STOCKS, MIN_CASH, MIN_STOCKS
from .model2 import share_limits
from .model3 import GAP_TARGET, TIME_LIMIT
from .model4 import INTEREST_RATE, MAX_LOAN, net_return_lower_bound, validate_portfolio

INTEGER_TOL = 1e-6


def evaluate_integer(stocks, covariance, raw_shares, flags, cash, loan, objective):
    rounded = np.rint(raw_shares)
    residual = max(abs(raw_shares - rounded))
    shares = rounded.astype(np.int64) if residual <= INTEGER_TOL else raw_shares
    portfolio, summary, checks = validate_portfolio(stocks, covariance, shares, flags, cash, loan, objective)
    row = pd.DataFrame([("raw_integer_share_residual", residual, residual <= INTEGER_TOL)],
                       columns=checks.columns)
    return portfolio, summary, pd.concat([checks, row], ignore_index=True)


def integer_warm_start(stocks, covariance, previous):
    """Search a small neighborhood of feasible lot counts on Model 4's support."""
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    active = np.flatnonzero(previous["selection"].to_numpy() > .5)
    lower, upper = share_limits(prices)
    centers = np.floor(previous["shares"].to_numpy()[active]).astype(int)
    intervals = [range(max(lower[i], q - 2), min(upper[i], q + 2) + 1)
                 for i, q in zip(active, centers)]
    flags = np.zeros(len(prices))
    flags[active] = 1
    local_prices = prices[active]
    local_means = means[active]
    local_cov = covariance.to_numpy()[np.ix_(active, active)]
    best = None
    for lots in product(*intervals):
        amounts = local_prices * np.array(lots)
        invested = amounts.sum()
        gross = local_means @ amounts
        volatility_dollars = sqrt(amounts @ local_cov @ amounts)
        # At fixed stock holdings, the smallest loan meeting budget and exact
        # Sharpe maximizes net expected profit.
        loan = max(0, invested + MIN_CASH - CAPITAL, (gross - volatility_dollars) / INTEREST_RATE)
        if loan > MAX_LOAN:
            continue
        cash = CAPITAL + loan - invested
        profit = gross - INTEREST_RATE * loan
        if best is None or profit > best[-1]:
            shares = np.zeros(len(prices), dtype=np.int64)
            shares[active] = lots
            best = shares, flags, cash, loan, profit
    if best is None:
        return None
    audited = evaluate_integer(stocks, covariance, *best)
    if not audited[2].passed.all():
        raise ValueError("Constructed integer warm start failed validation")
    return audited


def solve(stocks, covariance, warm, model4_upper):
    lower = net_return_lower_bound(stocks, covariance)
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    matrix = covariance.to_numpy()
    n = len(stocks)
    min_lots, max_lots = share_limits(prices)
    model = Model("Model5_exact_sharpe_integer_shares")
    model.setRealParam("limits/time", TIME_LIMIT)
    model.setRealParam("limits/gap", GAP_TARGET)
    model.setRealParam("numerics/feastol", 1e-9)
    model.setIntParam("display/verblevel", 3)
    shares = [model.addVar(f"x_{ticker}", vtype="I", lb=0, ub=int(max_lots[i]))
              for i, ticker in enumerate(stocks.index)]
    flags = [model.addVar(f"y_{ticker}", vtype="B") for ticker in stocks.index]
    cash = model.addVar("cash_weight", lb=MIN_CASH / CAPITAL, ub=1 + MAX_LOAN / CAPITAL)
    loan = model.addVar("loan_weight", ub=MAX_LOAN / CAPITAL)
    net = model.addVar("net_return", lb=lower, ub=model4_upper / CAPITAL)
    price_weights = prices / CAPITAL
    w = [model.addVar(f"w_{ticker}", ub=.5) for ticker in stocks.index]
    for wi, coefficient, x in zip(w, price_weights, shares):
        model.addCons(wi == coefficient * x)
    model.addCons(quicksum(w) + cash == 1 + loan, name="budget")
    model.addCons(quicksum(flags) >= MIN_STOCKS)
    model.addCons(quicksum(flags) <= MAX_STOCKS)
    for x, y, minimum, maximum in zip(shares, flags, min_lots, max_lots):
        model.addCons(x >= int(minimum) * y)
        model.addCons(x <= int(maximum) * y)
    model.addCons(net == quicksum(mi * wi for mi, wi in zip(means, w)) - INTEREST_RATE * loan)
    variance = quicksum(float((1 if i == j else 2) * matrix[i, j]) * w[i] * w[j]
                        for i in range(n) for j in range(i, n))
    model.addCons(net * net <= variance, name="exact_squared_sharpe")
    model.setObjective(net, "maximize")

    stored = False
    if warm is not None:
        portfolio, summary, _ = warm
        solution = model.createSol()
        for i, (x, y, wi) in enumerate(zip(shares, flags, w)):
            model.setSolVal(solution, x, int(portfolio["shares"].iloc[i]))
            model.setSolVal(solution, y, float(portfolio["selection"].iloc[i] > .5))
            model.setSolVal(solution, wi, float(portfolio["portfolio_weight"].iloc[i]))
        model.setSolVal(solution, cash, summary["cash"] / CAPITAL)
        model.setSolVal(solution, loan, summary["loan"] / CAPITAL)
        model.setSolVal(solution, net, summary["expected_annual_return"])
        stored = model.addSol(solution)

    start = perf_counter()
    model.optimize()
    elapsed = perf_counter() - start
    dual = model.getDualbound()
    diagnostics = {
        "solver_status": str(model.getStatus()), "solver_seconds": elapsed,
        "solver_nodes": model.getNNodes(), "solver_gap": model.getGap(), "warm_start_stored": stored,
        "model4_upper_bound_usd": model4_upper,
        "scip_upper_bound_usd": None if not np.isfinite(dual) or model.isInfinity(abs(dual)) else CAPITAL * dual,
        "net_return_lower_bound": lower,
    }
    candidates = []
    for sol in model.getSols():
        candidates.append(evaluate_integer(
            stocks, covariance, np.array([model.getSolVal(sol, x) for x in shares]),
            np.array([model.getSolVal(sol, y) for y in flags]), CAPITAL * model.getSolVal(sol, cash),
            CAPITAL * model.getSolVal(sol, loan), CAPITAL * model.getSolVal(sol, net),
        ))
    return diagnostics, candidates
