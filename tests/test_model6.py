from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from run_model6 import load_benchmark
from src.baseline_model import load_inputs
from src.model2 import share_limits
from src.model6 import assess
from src.model3 import SHARPE_TOL

ROOT = Path(__file__).resolve().parents[1]


def test_model6_revalidates_both_benchmarks_and_signed_short_proceeds():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    full, leveraged, checks = load_benchmark(stocks, covariance, "model2")
    _, long_only, model5_checks = load_benchmark(stocks, covariance, "model5")
    assert checks.passed.all() and model5_checks.passed.all()
    assert leveraged["expected_annual_net_profit"] > long_only["expected_annual_net_profit"] > 0
    assert leveraged["short_exposure"] > 0
    assert leveraged["long_exposure"] + leveraged["cash"] == pytest.approx(
        1_000_000 + leveraged["loan"] + leveraged["short_exposure"], abs=.01)
    assert (full.loc[full.shares < 0, "expected_annual_profit"] < 0).all()


def test_validation_detects_simultaneous_long_and_short_even_when_net_is_unchanged():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    frame, summary, _ = load_benchmark(stocks, covariance, "model2")
    long = frame.long_shares.to_numpy().copy()
    short = frame.short_shares.to_numpy().copy()
    i = np.flatnonzero(short)[0]
    long[i] += 1
    short[i] += 1
    _, _, checks = assess(stocks, covariance, long, short, long > 0, short > 0,
                          summary["cash"], summary["loan"], summary["expected_annual_net_profit"])
    assert not checks.set_index("check").loc["no_simultaneous_long_and_short", "passed"]


def test_original_sharpe_allows_a_negative_return_even_if_squaring_would_reject_it():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    baseline = pd.read_csv(ROOT / "outputs/baseline/portfolio_all_stocks.csv", index_col="ticker").loc[stocks.index]
    prices = stocks.purchase_price.to_numpy()
    selected = baseline.selection.to_numpy() > .5
    minimum, maximum = share_limits(prices)
    short = np.where(selected, np.clip(np.rint(baseline.shares), minimum, maximum), 0)
    long = np.zeros_like(short)
    cash = 1_000_000 + short @ prices
    profit = -(short * prices) @ stocks.expected_annual_return.to_numpy()
    _, summary, checks = assess(stocks, covariance, long, short, long > 0, short > 0,
                                cash, 0, profit)
    assert checks.passed.all()
    assert summary["sharpe_zero_risk_free_rate"] < -1


def test_model6_saved_solution_recalculates_full_signed_covariance_and_profit():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    output = ROOT / "outputs/model6"
    p = pd.read_csv(output / "portfolio_all_stocks.csv", index_col="ticker")
    s = pd.read_csv(output / "portfolio_summary.csv").iloc[0]
    assert p.index.equals(stocks.index)
    assert np.issubdtype(p.long_shares.dtype, np.integer) and np.issubdtype(p.short_shares.dtype, np.integer)
    assert ((p.long_shares >= 0) & (p.short_shares >= 0)).all()
    assert not ((p.long_shares > 0) & (p.short_shares > 0)).any()
    np.testing.assert_array_equal(p.shares, p.long_shares - p.short_shares)
    dollars = p.shares * stocks.purchase_price
    weights = dollars.to_numpy() / 1_000_000
    np.testing.assert_allclose(p.portfolio_weight, weights)
    gross = dollars @ stocks.expected_annual_return
    net = gross - .05 * s.loan
    variance = weights @ covariance.to_numpy() @ weights
    sharpe = net / 1_000_000 / np.sqrt(variance)
    assert np.any(weights < 0)
    assert dollars.sum() + s.cash == pytest.approx(1_000_000 + s.loan, abs=.01)
    assert gross == pytest.approx(s.expected_annual_gross_profit)
    assert net == pytest.approx(s.expected_annual_net_profit)
    assert variance == pytest.approx(s.annual_variance)
    assert sharpe == pytest.approx(s.sharpe_zero_risk_free_rate)
    assert sharpe <= 1 + SHARPE_TOL
    assert s.initial_feasible_lower_bound_usd <= s.expected_annual_net_profit <= s.global_upper_bound_usd
    assert pd.read_csv(output / "constraint_validation.csv").passed.all()
    comparison = pd.read_csv(output / "model_comparison.csv").set_index("model")
    assert pd.isna(comparison.loc["model2", "global_upper_bound_usd"])
    assert pd.isna(comparison.loc["model5", "global_upper_bound_usd"])
    assert comparison.loc["model6", "global_upper_bound_usd"] == pytest.approx(s.global_upper_bound_usd)
