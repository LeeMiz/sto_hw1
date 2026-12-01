from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline_model import load_inputs
from src.model4 import DOLLAR_TOL, MAX_LOAN, SHARPE_TOL, net_return_lower_bound, validate_portfolio

ROOT = Path(__file__).resolve().parents[1]


def test_squared_constraint_requires_nonnegative_net_return():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    assert net_return_lower_bound(stocks, covariance) == pytest.approx(
        .48 * stocks.expected_annual_return.min() - .025)
    with pytest.raises(ValueError, match="Nonnegative net expected return"):
        net_return_lower_bound(stocks.assign(expected_annual_return=.01), covariance)


def test_zero_loan_model3_is_a_valid_model4_incumbent():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    prior = ROOT / "outputs/model3"
    frame = pd.read_csv(prior / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
    summary = pd.read_csv(prior / "portfolio_summary.csv").iloc[0]
    _, evaluated, checks = validate_portfolio(stocks, covariance, frame.shares.to_numpy(),
                                              frame.selection.to_numpy(), summary.cash, 0,
                                              summary.expected_annual_profit)
    assert checks.passed.all()
    assert evaluated["expected_annual_net_profit"] == pytest.approx(summary.expected_annual_profit)
    _, _, bad_budget = validate_portfolio(stocks, covariance, frame.shares.to_numpy(),
                                         frame.selection.to_numpy(), summary.cash, 10_000,
                                         summary.expected_annual_profit - 500)
    assert not bad_budget.set_index("check").loc["budget_residual_usd", "passed"]


def test_model4_recalculates_exported_loan_and_exact_sharpe():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    output = ROOT / "outputs/model4"
    portfolio = pd.read_csv(output / "portfolio_all_stocks.csv", index_col="ticker")
    assert portfolio.index.equals(stocks.index)
    summary = pd.read_csv(output / "portfolio_summary.csv").iloc[0]
    dollars = portfolio.shares.to_numpy() * stocks.purchase_price.to_numpy()
    w = dollars / 1_000_000
    gross = dollars @ stocks.expected_annual_return.to_numpy()
    assert -DOLLAR_TOL <= summary.loan <= MAX_LOAN + DOLLAR_TOL
    net = gross - .05 * summary.loan
    var = w @ covariance.to_numpy() @ w
    sharpe = net / 1_000_000 / np.sqrt(var)
    assert dollars.sum() + summary.cash == pytest.approx(1_000_000 + summary.loan, abs=.01)
    assert summary.annual_interest_cost == pytest.approx(.05 * summary.loan)
    assert summary.expected_annual_gross_profit == pytest.approx(gross)
    assert summary.expected_annual_net_profit == pytest.approx(net)
    assert summary.annual_variance == pytest.approx(var)
    assert summary.sharpe_zero_risk_free_rate == pytest.approx(sharpe)
    assert sharpe <= 1 + SHARPE_TOL
    assert summary.model3_lower_bound_usd <= net + .01
    assert summary.absolute_gap_usd == pytest.approx(
        summary.global_upper_bound_usd - summary.expected_annual_net_profit)
    assert pd.read_csv(output / "constraint_validation.csv").passed.all()
