from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline_model import load_inputs
from src.preliminary_model2 import SHARPE_TOL, big_m, solve_model2, tangent_coefficients

ROOT = Path(__file__).resolve().parents[1]


def test_covariance_tangents_touch_and_underestimate():
    covariance = np.array([[.16, .03], [.03, .09]])
    references = np.array([[.4, .5], [1., 0.], [0., 1.]])
    tangents = tangent_coefficients(covariance, references)
    exact_at_references = np.sqrt(np.einsum("ij,jk,ik->i", references, covariance, references))
    np.testing.assert_allclose(np.einsum("ij,ij->i", tangents, references), exact_at_references)
    weights = np.array([[.8, .1], [.1, .8], [.25, .25], [.0, .0]])
    exact = np.sqrt(np.einsum("ij,jk,ik->i", weights, covariance, weights))
    assert np.all(weights @ tangents.T <= exact[:, None] + 1e-12)
    means = np.array([.12, .11])
    assert np.all(weights @ (means - tangents).T <= big_m(means, tangents) + 1e-12)


def test_model_selects_one_tangent_instead_of_requiring_all():
    means = np.full(4, .10)
    good_and_bad = np.array([[.20] * 4, [0.] * 4])
    result, _ = solve_model2(means, good_and_bad)
    assert result.success
    np.testing.assert_allclose(result.x[-2:], [1, 0])
    assert -result.fun == pytest.approx(90_000)
    infeasible, _ = solve_model2(means, good_and_bad[1:])
    assert infeasible.status == 2


def test_model2_outputs_are_exactly_checked_and_refinements_are_nested():
    output = ROOT / "outputs/preliminary_model2"
    stocks, covariance = load_inputs(ROOT / "data/processed")
    portfolio = pd.read_csv(output / "portfolio_all_stocks.csv", index_col="ticker")
    summary = pd.read_csv(output / "portfolio_summary.csv").iloc[0]
    analysis = pd.read_csv(output / "approximation_analysis.csv")
    assert portfolio.index.equals(stocks.index)
    assert analysis.iloc[0].reference_count == 21
    assert (analysis.reference_count.diff().dropna() > 0).all()
    assert (analysis.expected_annual_profit.dropna().diff().dropna() >= -1e-5).all()
    w = portfolio.portfolio_weight.to_numpy()
    volatility = np.sqrt(w @ covariance.to_numpy() @ w)
    annual_return = w @ stocks.expected_annual_return.to_numpy()
    assert annual_return / volatility == pytest.approx(summary.sharpe_zero_risk_free_rate)
    assert annual_return / volatility <= 1 + SHARPE_TOL
    assert summary.approximated_annual_standard_deviation <= volatility + 1e-9
    assert summary.absolute_approximation_error == pytest.approx(
        abs(volatility - summary.approximated_annual_standard_deviation), abs=1e-12)
    checks = pd.read_csv(output / "constraint_validation.csv")
    assert checks.passed.all()
