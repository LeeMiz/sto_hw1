import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline_model import load_inputs
from src.model2 import SHARPE_TOL, big_m, share_limits, solve_model2, tangent_coefficients

ROOT = Path(__file__).resolve().parents[1]


def test_signed_tangents_and_big_m_allow_short_proceeds_and_loan():
    covariance = np.eye(4) * .09
    references = np.array([[.5, .5, .5, -.12], [-.5, .5, -.5, .5]])
    weights = np.array([[.5, .5, .5, -.12], [-.5, .5, -.5, .5], [.3, -.5, .3, -.5]])
    loans = np.array([.5, 0, 0])
    means = np.array([.30, .17, .25, .10])
    tangents = tangent_coefficients(covariance, references)
    exact = np.sqrt(np.einsum("ij,jk,ik->i", weights, covariance, weights))
    assert np.all(weights @ tangents.T <= exact[:, None] + 1e-12)
    np.testing.assert_allclose(np.diag(weights[:2] @ tangents.T), exact[:2])
    assert np.all(weights @ (means - tangents).T - .05 * loans[:, None] <= big_m(means, tangents))


def test_full_milp_selects_one_tangent_and_uses_integer_shares():
    prices = np.array([123.45, 400., 80., 145.23])
    means = np.array([.30, .26, .22, .04])
    good, bad = np.array([.50, .50, .50, -.50]), np.zeros(4)
    result, _ = solve_model2(prices, means, np.vstack([good, bad]))
    assert result.success
    np.testing.assert_allclose(result.x[-2:], [1, 0])
    np.testing.assert_allclose(result.x[:8], np.rint(result.x[:8]))
    assert result.x[7] > 0
    minimum, maximum = share_limits(prices)
    assert np.all(minimum * prices >= 120_000 - 1e-9)
    assert np.all(maximum * prices <= 500_000 + 1e-9)


def test_saved_full_solution_independently_recalculates_net_and_exact_risk():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    output = ROOT / "outputs/model2"
    portfolio = pd.read_csv(output / "portfolio_all_stocks.csv", index_col="ticker")
    summary = pd.read_csv(output / "portfolio_summary.csv").iloc[0]
    assert portfolio.index.equals(stocks.index)
    shares = portfolio.shares.to_numpy()
    np.testing.assert_array_equal(shares, np.rint(shares))
    np.testing.assert_array_equal(shares, portfolio.long_shares - portfolio.short_shares)
    assert not ((portfolio.long_shares > 0) & (portfolio.short_shares > 0)).any()
    dollars = shares * stocks.purchase_price.to_numpy()
    weights = dollars / 1_000_000
    selected = dollars[dollars != 0]
    assert 4 <= len(selected) <= 8
    assert np.all((abs(selected) >= 120_000 - 1e-6) & (abs(selected) <= 500_000 + 1e-6))
    assert summary.cash >= 100_000 - .01
    assert 0 <= summary.loan <= 500_000 + .01
    assert dollars.sum() + summary.cash == pytest.approx(1_000_000 + summary.loan, abs=.01)
    assert summary.annual_interest_cost == pytest.approx(.05 * summary.loan)
    assert summary.gross_stock_exposure == pytest.approx(abs(dollars).sum())
    assert summary.net_stock_exposure == pytest.approx(dollars.sum())
    gross = dollars @ stocks.expected_annual_return.to_numpy()
    net = gross - .05 * summary.loan
    variance = weights @ covariance.to_numpy() @ weights
    sharpe = net / 1_000_000 / np.sqrt(variance)
    assert gross == pytest.approx(summary.expected_annual_gross_profit)
    assert net == pytest.approx(summary.expected_annual_net_profit)
    assert variance == pytest.approx(summary.annual_variance)
    assert sharpe == pytest.approx(summary.sharpe_zero_risk_free_rate)
    assert sharpe <= 1 + SHARPE_TOL
    assert net / 1_000_000 <= summary.approximated_annual_standard_deviation + 1e-8
    assert summary.approximated_annual_standard_deviation <= np.sqrt(variance) + 1e-8
    assert pd.read_csv(output / "constraint_validation.csv").passed.all()
    comparison = pd.read_csv(output / "model_comparison.csv").set_index("model")
    for row in comparison.itertuples():
        assert len(json.loads(row.stock_allocations_usd)) == row.selected_stock_count
    assert set(json.loads(comparison.loc["model1", "stock_allocations_usd"])) == {
        "AAPL", "AMZN", "CRM", "NVDA",
    }
