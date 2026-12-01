"""Recompute financing, holdings and the exact signed covariance risk."""

from math import fsum, sqrt

import numpy as np
import pandas as pd

from src.model3 import DOLLAR_TOL, SHARPE_TOL
from src.model5 import INTEGER_TOL


def validate(stocks, covariance, params, long, short, yl, ys, cash, loan, objective):
    raw = np.r_[long, short]
    error = max(abs(raw - np.rint(raw)))
    if error <= INTEGER_TOL:
        long, short = np.rint(raw).astype(np.int64).reshape(2, len(stocks))
    flags = np.r_[yl, ys]
    flag_error = max(np.minimum(abs(flags), abs(flags - 1)))
    prices = stocks.purchase_price.to_numpy()
    means = stocks.expected_annual_return.to_numpy()
    shares = long - short
    amounts = shares * prices
    weights = amounts / params.capital
    profits = amounts * means
    gross = fsum(profits)
    interest = params.interest_rate * loan
    net = gross - interest
    annual_return = net / params.capital
    matrix = covariance.to_numpy()
    variance = fsum(wi * cij * wj for wi, row in zip(weights, matrix) for cij, wj in zip(row, weights))
    sd = sqrt(max(0, variance))
    sharpe = annual_return / sd if sd > 0 else float("inf")
    count = int(np.count_nonzero(shares))
    selected = (yl > .5).astype(int) + (ys > .5).astype(int)
    lower = min(abs(amounts) - params.min_weight * params.capital * selected)
    upper = min(params.max_weight * params.capital * selected - abs(amounts))
    budget = fsum(amounts) + cash - params.capital - loan
    checks = [
        ("integer_shares", error, error <= INTEGER_TOL),
        ("nonnegative_direction_quantities", min(raw), min(raw) >= -INTEGER_TOL),
        ("binary_directions", flag_error, flag_error <= 1e-8),
        ("exclusive_directions", int(np.count_nonzero((long > 0) & (short > 0))),
         not np.any((long > 0) & (short > 0)) and np.all(selected <= 1)),
        ("direction_selection_matches", count,
         np.array_equal(long > 0, yl > .5) and np.array_equal(short > 0, ys > .5)),
        ("stock_count", count, params.min_stocks <= count <= params.max_stocks),
        ("minimum_absolute_position_slack_usd", lower, lower >= -DOLLAR_TOL),
        ("maximum_absolute_position_slack_usd", upper, upper >= -DOLLAR_TOL),
        ("signed_budget_residual_usd", budget, abs(budget) <= DOLLAR_TOL),
        ("minimum_cash_usd", cash, cash >= params.min_cash - DOLLAR_TOL),
        ("loan_amount_usd", loan, -DOLLAR_TOL <= loan <= params.max_loan + DOLLAR_TOL),
        ("signed_profit_recalculation", gross, abs(gross - params.capital * (means @ weights)) <= DOLLAR_TOL),
        ("objective_residual_usd", net - objective, abs(net - objective) <= DOLLAR_TOL),
        ("variance_recalculation", variance, abs(variance - weights @ matrix @ weights) <= 1e-10),
        ("positive_standard_deviation", sd, sd > 0),
        ("exact_sharpe_cap", sharpe, np.isfinite(sharpe) and sharpe <= params.max_sharpe + SHARPE_TOL),
    ]
    metrics = {
        "expected_annual_gross_profit": gross, "annual_interest_cost": interest, "expected_net_profit": net,
        "expected_annual_return": annual_return, "annual_variance": variance, "annual_std": sd,
        "sharpe_ratio": sharpe, "loan_amount": loan, "cash": cash, "stock_count": count,
        "long_count": int(np.count_nonzero(long)), "short_count": int(np.count_nonzero(short)),
        "gross_stock_exposure": fsum(abs(amounts)), "net_stock_exposure": fsum(amounts),
    }
    portfolio = stocks[["company_name", "purchase_price", "expected_annual_return"]].assign(
        position=np.where(shares > 0, "long", np.where(shares < 0, "short", "none")), shares=shares,
        long_shares=long, short_shares=short, investment_amount=amounts, portfolio_weight=weights,
        expected_annual_profit=profits,
    ).rename_axis("ticker").reset_index()
    return portfolio, metrics, pd.DataFrame(checks, columns=["check", "observed", "passed"])


def validate_holdings(stocks, covariance, params, frame, cash, loan, objective):
    ordered = frame.set_index("ticker").loc[stocks.index]
    long = ordered.long_shares.to_numpy()
    short = ordered.short_shares.to_numpy()
    return validate(stocks, covariance, params, long, short, long > 0, short > 0, cash, loan, objective)
