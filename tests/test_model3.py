from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline_model import load_inputs
from src.model3 import DOLLAR_TOL, SHARPE_TOL, validate_inputs, validate_portfolio

ROOT = Path(__file__).resolve().parents[1]


def test_model3_validates_preliminary_benchmark_and_rejects_baseline_sharpe():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    validate_inputs(stocks, covariance)
    for folder, expected in [("baseline", False), ("preliminary_model2", True)]:
        path = ROOT / "outputs" / folder
        allocation = pd.read_csv(path / "portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
        summary = pd.read_csv(path / "portfolio_summary.csv").iloc[0]
        _, _, checks = validate_portfolio(stocks, covariance, allocation.shares.to_numpy(),
                                         allocation.selection.to_numpy(), summary.cash,
                                         summary.expected_annual_profit)
        assert bool(checks.passed.all()) is expected
        if not expected:
            assert checks.loc[~checks.passed, "check"].tolist() == ["exact_sharpe_limit"]


def test_model3_guards_the_assumptions_required_to_square_sharpe():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    with pytest.raises(ValueError, match="Positive estimated returns"):
        validate_inputs(stocks.assign(expected_annual_return=-.1), covariance)
    with pytest.raises(ValueError, match="Positive definite covariance"):
        validate_inputs(stocks, covariance * 0)


def test_model3_saved_results_and_bounds():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    output = ROOT / "outputs/model3"
    positions = pd.read_csv(output / "portfolio_all_stocks.csv", index_col="ticker")
    assert positions.index.equals(stocks.index)
    metrics = pd.read_csv(output / "portfolio_summary.csv").iloc[0]
    dollars = positions.shares.to_numpy() * stocks.purchase_price.to_numpy()
    weights = dollars / 1_000_000
    annual_return = weights @ stocks.expected_annual_return.to_numpy()
    variance = weights @ covariance.to_numpy() @ weights
    assert metrics.expected_annual_profit == pytest.approx(annual_return * 1_000_000)
    assert metrics.annual_variance == pytest.approx(variance)
    assert metrics.sharpe_zero_risk_free_rate == pytest.approx(annual_return / np.sqrt(variance))
    assert annual_return / np.sqrt(variance) <= 1 + SHARPE_TOL
    assert metrics.initial_feasible_lower_bound_usd <= metrics.expected_annual_profit + DOLLAR_TOL
    assert metrics.expected_annual_profit <= metrics.global_upper_bound_usd <= metrics.baseline_upper_bound_usd
    assert metrics.absolute_gap_usd == pytest.approx(metrics.global_upper_bound_usd - metrics.expected_annual_profit)
    assert pd.read_csv(output / "constraint_validation.csv").passed.all()
