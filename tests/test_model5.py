from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline_model import load_inputs
from src.model3 import SHARPE_TOL
from src.model5 import evaluate_integer, integer_warm_start

ROOT = Path(__file__).resolve().parents[1]


def test_model4_fractional_holdings_fail_integer_check_and_repair_passes():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    path = ROOT / "outputs/model4"
    prior = pd.read_csv(path / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
    m = pd.read_csv(path / "portfolio_summary.csv").iloc[0]
    _, _, raw = evaluate_integer(stocks, covariance, prior.shares.to_numpy(), prior.selection.to_numpy(),
                                 m.cash, m.loan, m.expected_annual_net_profit)
    assert not raw.set_index("check").loc["raw_integer_share_residual", "passed"]
    portfolio, summary, checks = integer_warm_start(stocks, covariance, prior)
    assert checks.passed.all()
    assert np.issubdtype(portfolio.shares.dtype, np.integer)
    assert summary["expected_annual_net_profit"] <= m.global_upper_bound_usd + .01


def test_model5_saved_integer_shares_recalculate_exact_sharpe_and_respect_bound():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    output = ROOT / "outputs/model5"
    portfolio = pd.read_csv(output / "portfolio_all_stocks.csv", index_col="ticker")
    assert portfolio.index.equals(stocks.index)
    assert np.issubdtype(portfolio.shares.dtype, np.integer)
    summary = pd.read_csv(output / "portfolio_summary.csv").iloc[0]
    amounts = portfolio.shares.to_numpy() * stocks.purchase_price.to_numpy()
    w = amounts / 1_000_000
    net = amounts @ stocks.expected_annual_return.to_numpy() - .05 * summary.loan
    variance = w @ covariance.to_numpy() @ w
    sharpe = net / 1_000_000 / np.sqrt(variance)
    np.testing.assert_allclose(amounts, portfolio.investment_amount)
    assert net == pytest.approx(summary.expected_annual_net_profit)
    assert sharpe == pytest.approx(summary.sharpe_zero_risk_free_rate)
    assert sharpe <= 1 + SHARPE_TOL
    assert summary.expected_annual_net_profit <= summary.global_upper_bound_usd <= summary.model4_upper_bound_usd + .01
    assert pd.read_csv(output / "constraint_validation.csv").passed.all()
