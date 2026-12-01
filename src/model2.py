"""Full investment MILP with a conservative union of Sharpe tangents."""

from math import fsum, sqrt
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .baseline_model import CAPITAL, MAX_INVESTMENT, MAX_STOCKS, MIN_CASH, MIN_INVESTMENT, MIN_STOCKS
from .preliminary_model2 import tangent_coefficients

MAX_LOAN = 500_000
INTEREST_RATE = .05
SHARPE_TOL = 1e-8
WEIGHT_TOL = 1e-8
DOLLAR_TOL = .01
MIP_GAP = 1e-8
TIME_LIMIT = 45


def big_m(means, tangents):
    """Bound each inactive row over signed positions and the loan budget."""
    coefficients = means - tangents
    candidates = []
    for t in (0, INTEREST_RATE):
        largest = np.sort(abs(coefficients - t), axis=1)[:, -MAX_STOCKS:]
        candidates.append(
            MAX_INVESTMENT / CAPITAL * largest.sum(axis=1)
            + MAX_LOAN / CAPITAL * max(0, t - INTEREST_RATE)
            + (1 - MIN_CASH / CAPITAL) * t
        )
    return np.minimum(*candidates)


def share_limits(prices):
    # Opening prices in the cached data are quoted in cents. Integer arithmetic
    # preserves exact endpoints for the dollar position limits.
    cents = np.rint(prices * 100).astype(np.int64)
    if not np.allclose(cents, prices * 100, rtol=0, atol=1e-7):
        raise ValueError("Model 2 requires purchase prices quoted to the cent")
    return ((MIN_INVESTMENT * 100 + cents - 1) // cents, MAX_INVESTMENT * 100 // cents)


def solve_model2(prices, means, tangents):
    n, k = len(prices), len(tangents)
    # Variables: long shares, short shares, long/short flags, cash/loan weights, tangent flags.
    width = 4 * n + 2 + k
    rows, lower, upper = [], [], []

    def add(row, lo, hi):
        rows.append(row)
        lower.append(lo)
        upper.append(hi)

    price_weights = prices / CAPITAL
    signed_prices = np.r_[price_weights, -price_weights]
    row = np.zeros(width)
    row[:2 * n] = signed_prices
    row[4 * n:4 * n + 2] = [1, -1]
    add(row, 1, 1)
    row = np.zeros(width)
    row[2 * n:4 * n] = 1
    add(row, MIN_STOCKS, MAX_STOCKS)
    minimum, maximum = share_limits(prices)
    for i in range(n):
        row = np.zeros(width)
        row[[2 * n + i, 3 * n + i]] = 1
        add(row, 0, 1)
        for shares in (i, n + i):
            row = np.zeros(width)
            row[shares] = 1
            row[2 * n + shares] = -minimum[i]
            add(row, 0, np.inf)
            row = row.copy()
            row[2 * n + shares] = -maximum[i]
            add(row, -np.inf, 0)
    for j, (tangent, bound) in enumerate(zip(tangents, big_m(means, tangents))):
        row = np.zeros(width)
        row[:2 * n] = signed_prices * np.tile(means - tangent, 2)
        row[4 * n + 1] = -INTEREST_RATE
        row[4 * n + 2 + j] = bound
        add(row, -np.inf, bound)
    row = np.zeros(width)
    row[-k:] = 1
    add(row, 1, 1)
    objective = np.r_[-prices * means, prices * means, np.zeros(2 * n + 1),
                     CAPITAL * INTEREST_RATE, np.zeros(k)]
    started = perf_counter()
    result = milp(
        objective,
        integrality=np.r_[np.ones(4 * n), 0, 0, np.ones(k)],
        bounds=Bounds(
            np.r_[np.zeros(4 * n), MIN_CASH / CAPITAL, 0, np.zeros(k)],
            np.r_[np.tile(maximum, 2), np.ones(2 * n), np.inf, MAX_LOAN / CAPITAL, np.ones(k)],
        ),
        constraints=LinearConstraint(np.array(rows), lower, upper),
        options={"mip_rel_gap": MIP_GAP, "time_limit": TIME_LIMIT},
    )
    return result, perf_counter() - started


def assess(stocks, covariance, tangents, result):
    n = len(stocks)
    raw_shares = result.x[:2 * n]
    raw_flags = np.r_[result.x[2 * n:4 * n], result.x[4 * n + 2:]]
    if not np.allclose(raw_shares, np.rint(raw_shares), atol=1e-6, rtol=0):
        raise ValueError("Solver shares are not integral within tolerance")
    if not np.allclose(raw_flags, np.clip(np.rint(raw_flags), 0, 1), atol=1e-7, rtol=0):
        raise ValueError("Solver selections are not binary within tolerance")
    long, short = np.rint(raw_shares).astype(np.int64).reshape(2, n)
    long_flag, short_flag = np.rint(raw_flags[:2 * n]).astype(int).reshape(2, n)
    chosen = np.rint(raw_flags[2 * n:]).astype(int)
    cash, loan = result.x[4 * n:4 * n + 2] * CAPITAL
    prices = stocks["purchase_price"].to_numpy()
    means = stocks["expected_annual_return"].to_numpy()
    shares = long - short
    dollars = shares * prices
    weights = dollars / CAPITAL
    gross_profit = fsum(dollars * means)
    interest = INTEREST_RATE * loan
    net_profit = gross_profit - interest
    expected_return = net_profit / CAPITAL
    matrix = covariance.to_numpy()
    variance = fsum(wi * cij * wj for wi, row in zip(weights, matrix) for cij, wj in zip(row, weights))
    volatility = sqrt(variance)
    sharpe = expected_return / volatility
    tangent_values = np.array([fsum(w * g for w, g in zip(weights, row)) for row in tangents])
    approximation = float(tangent_values.max())
    gap = volatility - approximation
    count = int(np.count_nonzero(shares))
    long_value = fsum(long * prices)
    short_value = fsum(short * prices)
    residual = fsum(dollars) + cash - CAPITAL - loan
    approx_pass = expected_return <= approximation + WEIGHT_TOL
    exact_pass = sharpe <= 1 + SHARPE_TOL
    flags = long_flag + short_flag
    big_m_slack = tangent_values + big_m(means, tangents) * (1 - chosen) - expected_return
    checks = [
        ("budget_residual_usd", residual, abs(residual) <= DOLLAR_TOL),
        ("cash_usd", cash, cash >= MIN_CASH - DOLLAR_TOL),
        ("loan_usd", loan, -DOLLAR_TOL <= loan <= MAX_LOAN + DOLLAR_TOL),
        ("interest_cost_usd", interest, abs(interest - .05 * loan) <= DOLLAR_TOL),
        ("minimum_raw_shares", raw_shares.min(), raw_shares.min() >= -1e-6),
        ("raw_share_integrality_error", max(abs(raw_shares - np.rint(raw_shares))), True),
        ("binary_selection_and_tangent_error", max(abs(raw_flags - np.rint(raw_flags))), True),
        ("distinct_stock_count", count, MIN_STOCKS <= count <= MAX_STOCKS),
        ("simultaneous_long_short_count", int(np.count_nonzero((long > 0) & (short > 0))),
         not np.any((long > 0) & (short > 0)) and np.all(flags <= 1)),
        ("selection_matches_positions", count,
         np.array_equal(long > 0, long_flag == 1) and np.array_equal(short > 0, short_flag == 1)),
        ("minimum_position_slack_usd", min(abs(dollars) - MIN_INVESTMENT * flags),
         np.all(abs(dollars) >= MIN_INVESTMENT * flags - DOLLAR_TOL)),
        ("maximum_position_slack_usd", min(MAX_INVESTMENT * flags - abs(dollars)),
         np.all(abs(dollars) <= MAX_INVESTMENT * flags + DOLLAR_TOL)),
        ("objective_residual_usd", net_profit + result.fun, abs(net_profit + result.fun) <= DOLLAR_TOL),
        ("variance_recalculation", variance, abs(variance - weights @ matrix @ weights) <= WEIGHT_TOL),
        ("exact_sharpe", sharpe, exact_pass),
        ("active_tangent_count", sum(chosen), sum(chosen) == 1),
        ("big_m_minimum_slack", min(big_m_slack), min(big_m_slack) >= -WEIGHT_TOL),
        ("approximated_sharpe_slack", approximation - expected_return, approx_pass),
        ("approximation_lower_bound_slack", gap, gap >= -WEIGHT_TOL),
    ]
    portfolio = stocks.drop(columns="annual_standard_deviation").assign(
        position=np.where(shares > 0, "long", np.where(shares < 0, "short", "none")),
        shares=shares, long_shares=long, short_shares=short, selection=flags,
        investment_amount=dollars, absolute_position_value=abs(dollars),
        portfolio_weight=weights, expected_annual_profit=dollars * means,
    )
    summary = {
        "selected_stock_count": count, "long_stock_count": int(sum(long_flag)),
        "short_stock_count": int(sum(short_flag)), "cash": cash, "cash_weight": cash / CAPITAL,
        "loan": loan, "annual_interest_cost": interest, "long_exposure": long_value,
        "short_exposure": short_value, "gross_stock_exposure": long_value + short_value,
        "net_stock_exposure": long_value - short_value,
        "expected_annual_gross_profit": gross_profit, "expected_annual_net_profit": net_profit,
        "expected_annual_return": expected_return, "annual_variance": variance,
        "annual_standard_deviation": volatility, "sharpe_zero_risk_free_rate": sharpe,
        "approximated_annual_standard_deviation": approximation,
        "absolute_approximation_error": abs(gap), "relative_approximation_error": abs(gap) / volatility,
        "post_solve_sharpe_compliance": "satisfied" if exact_pass else "violated",
        "approximated_sharpe_constraint_satisfied": approx_pass,
    }
    return portfolio, summary, pd.DataFrame(checks, columns=["check", "observed", "passed"])
