from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline_model import evaluate, independent_allocations, load_inputs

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


@pytest.mark.parametrize(("returns", "variance", "expected_sharpe"), [
    (-0.2, 0.04, -1.0), (0.0, 0.04, 0.0), (0.0, 0.0, None),
])
def test_risk_ratio_handles_nonpositive_returns_and_zero_volatility(returns, variance, expected_sharpe):
    stocks = pd.DataFrame({"company_name": ["Test"], "purchase_price": [100.0],
                           "expected_annual_return": [returns], "annual_standard_deviation": [np.sqrt(variance)]})
    _, summary = evaluate(stocks, pd.DataFrame([[variance]]), np.array([5000.0, 1.0, 500_000.0]))
    assert summary["assignment_risk_ratio"] is None
    assert summary["assignment_risk_constraint"].startswith("not_applicable")
    if expected_sharpe is None:
        assert summary["sharpe_zero_risk_free_rate"] is None
    else:
        assert summary["sharpe_zero_risk_free_rate"] == pytest.approx(expected_sharpe)
