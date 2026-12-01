from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline_model import check_solution, evaluate, independent_allocations, load_inputs, solve

ROOT = Path(__file__).resolve().parents[1]


def test_independent_allocation_respects_cash_and_negative_returns():
    returns = pd.Series([0.3, 0.2, -0.1, -0.2, -0.3], index=list("ABCDE"))
    candidates = independent_allocations(returns)
    profit, allocation = max(candidates.values(), key=lambda pair: pair[0])
    assert allocation.tolist() == [500_000, 160_000, 120_000, 120_000, 0]
    assert profit == pytest.approx(146_000)
    zero_profit, minimum_only = independent_allocations(returns.clip(upper=0))[4]
    assert zero_profit < 0
    assert minimum_only.sum() == 480_000


def test_covariance_aligns_both_axes(tmp_path):
    source = ROOT / "data/processed"
    (tmp_path / "stock_parameters.csv").write_bytes((source / "stock_parameters.csv").read_bytes())
    stocks, expected = load_inputs(source)
    expected.iloc[::-1, np.roll(np.arange(len(stocks)), 1)].to_csv(tmp_path / "covariance_matrix.csv")
    _, aligned = load_inputs(tmp_path)
    pd.testing.assert_frame_equal(aligned, expected, atol=1e-14)
    expected.iloc[:, :-1].to_csv(tmp_path / "covariance_matrix.csv")
    with pytest.raises(ValueError, match="Covariance tickers"):
        load_inputs(tmp_path)


@pytest.mark.parametrize(("returns", "variance", "expected_sharpe", "compliance"), [
    (-0.2, 0.04, -1.0, "satisfied"), (0.0, 0.04, 0.0, "satisfied"),
    (0.2, 0.04, 1.0, "satisfied"), (0.3, 0.04, 1.5, "violated"),
    (0.0, 0.0, None, "undefined_zero_or_near_zero_volatility"),
    (0.2, 0.0, None, "undefined_zero_or_near_zero_volatility"),
])
def test_sharpe_reporting(returns, variance, expected_sharpe, compliance):
    stocks = pd.DataFrame({"company_name": ["Test"], "purchase_price": [100.0],
                           "expected_annual_return": [returns], "annual_standard_deviation": [np.sqrt(variance)]})
    _, summary = evaluate(stocks, pd.DataFrame([[variance]]), np.array([5000.0, 1.0, 500_000.0]))
    assert summary["post_solve_sharpe_compliance"] == compliance
    if expected_sharpe is None:
        assert summary["sharpe_zero_risk_free_rate"] is None
    else:
        assert summary["sharpe_zero_risk_free_rate"] == pytest.approx(expected_sharpe)


def test_baseline_stays_optimal_when_reported_sharpe_exceeds_one():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    result = solve(stocks)
    assert result.success and result.status == 0
    portfolio, summary = evaluate(stocks, covariance, result.x)
    selected = portfolio.loc[portfolio["selection"] > 0.5, "investment_amount"]
    assert selected.to_dict() == pytest.approx({
        "AAPL": 120_000, "CRM": 120_000, "AMZN": 160_000, "NVDA": 500_000,
    })
    assert summary["cash"] == pytest.approx(100_000)
    assert summary["expected_annual_profit"] == pytest.approx(344_329.32027500053)
    assert summary["sharpe_zero_risk_free_rate"] == pytest.approx(1.0535787001649404)
    assert summary["post_solve_sharpe_compliance"] == "violated"
    assert check_solution(portfolio, summary, covariance, result, independent_allocations(
        stocks["expected_annual_return"]))["passed"].all()
