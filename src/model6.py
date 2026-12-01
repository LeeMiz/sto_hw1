"""Full exact Sharpe MIQCP with signed integer stock positions."""

from math import fsum, sqrt
from time import perf_counter

import numpy as np
import pandas as pd
from pyscipopt import Model, quicksum

from .baseline_model import CAPITAL, MAX_INVESTMENT, MAX_STOCKS, MIN_CASH, MIN_INVESTMENT, MIN_STOCKS
from .model2 import share_limits
from .model3 import DOLLAR_TOL, GAP_TARGET, SHARPE_TOL, TIME_LIMIT
from .model4 import INTEREST_RATE, MAX_LOAN
from .model5 import INTEGER_TOL


def assess(stocks, covariance, raw_long, raw_short, long_flag, short_flag, cash, loan, objective):
    raw = np.r_[raw_long, raw_short]
    share_error = max(abs(raw - np.rint(raw)))
    flags = np.r_[long_flag, short_flag]
    flag_error = max(np.minimum(abs(flags), abs(flags - 1)))
    long, short = raw_long, raw_short
    if share_error <= INTEGER_TOL:
        long, short = np.rint(raw).astype(np.int64).reshape(2, len(stocks))
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    shares = long - short
    dollars = shares * prices
    weights = dollars / CAPITAL
    profits = dollars * means
    long_exposure, short_exposure = fsum(long * prices), fsum(short * prices)
    gross = fsum(profits)
    interest = INTEREST_RATE * loan
    net = gross - interest
    expected = net / CAPITAL
    matrix = covariance.to_numpy()
    variance = fsum(wi * cij * wj for wi, row in zip(weights, matrix) for cij, wj in zip(row, weights))
    volatility = sqrt(max(0, variance))
    sharpe = expected / volatility if volatility > 0 else np.inf
    chosen = (long_flag > .5).astype(int) + (short_flag > .5).astype(int)
    count = int(np.count_nonzero(shares))
    budget = fsum(dollars) + cash - CAPITAL - loan
    minimum_slack = min(abs(dollars) - MIN_INVESTMENT * chosen)
    maximum_slack = min(MAX_INVESTMENT * chosen - abs(dollars))
    sharpe_pass = sharpe <= 1 + SHARPE_TOL
    checks = [
        ("nonnegative_raw_long_short_shares", min(raw), min(raw) >= -INTEGER_TOL),
        ("raw_integer_share_residual", share_error, share_error <= INTEGER_TOL),
        ("binary_direction_residual", flag_error, flag_error <= 1e-8),
        ("no_simultaneous_long_and_short", int(np.count_nonzero((long > 0) & (short > 0))),
         not np.any((long > 0) & (short > 0)) and np.all(chosen <= 1)),
        ("direction_flags_match_holdings", count,
         np.array_equal(long > 0, long_flag > .5) and np.array_equal(short > 0, short_flag > .5)),
        ("distinct_stock_count", count, MIN_STOCKS <= count <= MAX_STOCKS),
        ("absolute_minimum_position_slack_usd", minimum_slack, minimum_slack >= -DOLLAR_TOL),
        ("absolute_maximum_position_slack_usd", maximum_slack, maximum_slack >= -DOLLAR_TOL),
        ("budget_residual_with_short_proceeds_usd", budget, abs(budget) <= DOLLAR_TOL),
        ("cash_usd", cash, cash >= MIN_CASH - DOLLAR_TOL),
        ("loan_usd", loan, -DOLLAR_TOL <= loan <= MAX_LOAN + DOLLAR_TOL),
        ("annual_interest_usd", interest, abs(interest - loan / 20) <= DOLLAR_TOL),
        ("signed_gross_profit_usd", gross, abs(gross - CAPITAL * (means @ weights)) <= DOLLAR_TOL),
        ("net_objective_residual_usd", net - objective, abs(net - objective) <= DOLLAR_TOL),
        ("net_return_recalculation", expected, abs(expected - (means @ weights - interest / CAPITAL)) <= 1e-10),
        ("variance_recalculation", variance, abs(variance - weights @ matrix @ weights) <= 1e-10),
        ("positive_standard_deviation", volatility, volatility > 0),
        ("exact_sharpe", sharpe, sharpe_pass),
    ]
    portfolio = stocks.drop(columns="annual_standard_deviation").assign(
        position=np.where(shares > 0, "long", np.where(shares < 0, "short", "none")),
        shares=shares, long_shares=long, short_shares=short, selection=chosen,
        investment_amount=dollars, absolute_position_value=abs(dollars), portfolio_weight=weights,
        expected_annual_profit=profits,
    )
    summary = {
        "selected_stock_count": count, "long_stock_count": int(np.count_nonzero(long)),
        "short_stock_count": int(np.count_nonzero(short)), "cash": cash, "cash_weight": cash / CAPITAL,
        "loan": loan, "annual_interest_cost": interest, "long_exposure": long_exposure,
        "short_exposure": short_exposure, "gross_stock_exposure": long_exposure + short_exposure,
        "net_stock_exposure": fsum(dollars), "expected_annual_gross_profit": gross,
        "expected_annual_net_profit": net, "expected_annual_return": expected, "annual_variance": variance,
        "annual_standard_deviation": volatility, "sharpe_zero_risk_free_rate": sharpe,
        "post_solve_sharpe_compliance": "satisfied" if sharpe_pass else "violated",
    }
    return portfolio, summary, pd.DataFrame(checks, columns=["check", "observed", "passed"])


def solve(stocks, covariance, warm):
    matrix = covariance.to_numpy()
    if np.linalg.eigvalsh(matrix)[0] <= 0 or not warm[2].passed.all():
        raise ValueError("Positive definite covariance and a validated positive warm start are required")
    portfolio, summary, _ = warm
    if summary["expected_annual_net_profit"] <= 0:
        raise ValueError("Cannot restrict net return to be nonnegative")
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    n = len(stocks)
    limits, caps = share_limits(prices)
    analytic_upper = MAX_INVESTMENT * fsum(sorted(abs(means))[-MAX_STOCKS:])
    model = Model("Model6_full_exact_signed_sharpe")
    model.setRealParam("limits/time", TIME_LIMIT)
    model.setRealParam("limits/gap", GAP_TARGET)
    model.setRealParam("numerics/feastol", 1e-9)
    model.setIntParam("display/verblevel", 3)
    long = [model.addVar(f"long_{ticker}", vtype="I", ub=int(caps[i])) for i, ticker in enumerate(stocks.index)]
    short = [model.addVar(f"short_{ticker}", vtype="I", ub=int(caps[i])) for i, ticker in enumerate(stocks.index)]
    yl = [model.addVar(f"yl_{ticker}", vtype="B") for ticker in stocks.index]
    ys = [model.addVar(f"ys_{ticker}", vtype="B") for ticker in stocks.index]
    w = [model.addVar(f"w_{ticker}", lb=-.5, ub=.5) for ticker in stocks.index]
    cash = model.addVar("cash_weight", lb=MIN_CASH / CAPITAL)
    loan = model.addVar("loan_weight", ub=MAX_LOAN / CAPITAL)
    net = model.addVar("net_return", lb=0, ub=analytic_upper / CAPITAL)
    for i in range(n):
        model.addCons(w[i] == prices[i] / CAPITAL * (long[i] - short[i]))
        model.addCons(yl[i] + ys[i] <= 1)
        for x, y in ((long[i], yl[i]), (short[i], ys[i])):
            model.addCons(x >= int(limits[i]) * y)
            model.addCons(x <= int(caps[i]) * y)
    cardinality = quicksum(yl + ys)
    model.addCons(cardinality >= MIN_STOCKS)
    model.addCons(cardinality <= MAX_STOCKS)
    model.addCons(quicksum(w) + cash == 1 + loan, name="signed_budget")
    model.addCons(net == quicksum(mi * wi for mi, wi in zip(means, w)) - INTEREST_RATE * loan)
    variance = quicksum(float((1 if i == j else 2) * matrix[i, j]) * w[i] * w[j]
                        for i in range(n) for j in range(i, n))
    model.addCons(net * net <= variance, name="exact_squared_sharpe")
    model.setObjective(net, "maximize")
    start_sol = model.createSol()
    for i, row in enumerate(portfolio.itertuples()):
        for var, value in [(long[i], row.long_shares), (short[i], row.short_shares),
                           (yl[i], row.long_shares > 0), (ys[i], row.short_shares > 0),
                           (w[i], row.portfolio_weight)]:
            model.setSolVal(start_sol, var, float(value))
    model.setSolVal(start_sol, cash, summary["cash"] / CAPITAL)
    model.setSolVal(start_sol, loan, summary["loan"] / CAPITAL)
    model.setSolVal(start_sol, net, summary["expected_annual_return"])
    stored = model.addSol(start_sol)
    started = perf_counter()
    model.optimize()
    seconds = perf_counter() - started
    dual = model.getDualbound()
    diagnostics = {
        "solver_status": str(model.getStatus()), "solver_seconds": seconds,
        "solver_nodes": model.getNNodes(), "solver_gap": model.getGap(), "warm_start_stored": stored,
        "initial_upper_bound_usd": analytic_upper,
        "scip_upper_bound_usd": None if not np.isfinite(dual) or model.isInfinity(abs(dual)) else dual * CAPITAL,
    }
    candidates = []
    for sol in model.getSols():
        values = [np.array([model.getSolVal(sol, v) for v in vs]) for vs in (long, short, yl, ys)]
        candidates.append(assess(
            stocks, covariance, *values, CAPITAL * model.getSolVal(sol, cash),
            CAPITAL * model.getSolVal(sol, loan), CAPITAL * model.getSolVal(sol, net),
        ))
    return diagnostics, candidates
