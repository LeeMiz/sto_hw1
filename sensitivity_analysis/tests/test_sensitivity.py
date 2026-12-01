from dataclasses import asdict, replace
import json
from pathlib import Path

import pandas as pd
import pytest

from run_model6 import load_benchmark
from src.baseline_model import load_inputs
from sensitivity_analysis.config import BASELINE, DEFAULT_SETTINGS, EXPERIMENTS, scenario
from sensitivity_analysis.optimization import lot_bounds, optimize
from sensitivity_analysis.run_experiments import export, pack, save, use_baseline
from sensitivity_analysis.validation import validate_holdings

ROOT = Path(__file__).resolve().parents[2]


def test_baseline_parameters_and_solver_reuse():
    assert asdict(BASELINE) == dict(capital=1_000_000, max_sharpe=1, min_stocks=4,
                                    max_stocks=8, min_weight=.12, max_weight=.50,
                                    min_cash=100_000, max_loan=500_000, interest_rate=.05)
    assert use_baseline(scenario(2, 500_000), DEFAULT_SETTINGS)
    assert not use_baseline(scenario(2, 250_000), DEFAULT_SETTINGS)
    assert not use_baseline(BASELINE, replace(DEFAULT_SETTINGS, relative_gap=.01))


def test_ofat_changes_only_the_named_parameter():
    for experiment, (parameter, values) in EXPERIMENTS.items():
        for value in values:
            expected = asdict(BASELINE) | {parameter: value}
            assert asdict(scenario(experiment, value)) == expected
    with pytest.raises(ValueError):
        scenario(2, -1)


def test_original_metrics_and_scenario_specific_loan_validation():
    stocks, covariance = load_inputs(ROOT / "data/processed")
    portfolio, metrics, _ = load_benchmark(stocks, covariance, "model6")
    frame = portfolio.reset_index()
    financing = (metrics["cash"], metrics["loan"], metrics["expected_annual_net_profit"])
    _, metrics2, baseline_checks = validate_holdings(stocks, covariance, BASELINE, frame, *financing)
    assert baseline_checks.passed.all()
    assert metrics2["expected_net_profit"] == pytest.approx(metrics["expected_annual_net_profit"])
    assert metrics2["sharpe_ratio"] == pytest.approx(metrics["sharpe_zero_risk_free_rate"])
    _, _, checks = validate_holdings(stocks, covariance, scenario(2, 250_000), frame, *financing)
    assert checks.loc[~checks.passed, "check"].tolist() == ["loan_amount_usd"]
    _, _, checks = validate_holdings(stocks, covariance, scenario(1, .9), frame, *financing)
    assert checks.loc[~checks.passed, "check"].tolist() == ["exact_sharpe_cap"]
    minimum, maximum = lot_bounds(stocks.purchase_price.to_numpy(), scenario(3, .20))
    assert (minimum * stocks.purchase_price >= 120_000 - 1e-8).all()
    assert (maximum * stocks.purchase_price <= 200_000 + 1e-8).all()


def test_infeasible_results_export_empty_metrics_and_no_portfolio(tmp_path):
    record = pack({"solver_status": "infeasible", "objective_bound": None, "runtime_seconds": .1}, [])
    record["summary"].update(experiment_id=2, parameter_name="max_loan", parameter_value=0)
    save(tmp_path / "scenario.json", record)
    export([record], tmp_path, "max_loan")
    assert (tmp_path / "scenario.json").is_file()
    row = pd.read_csv(tmp_path / "summary.csv").iloc[0]
    assert row.solver_status == "infeasible" and pd.isna(row.expected_net_profit)
    assert pd.read_csv(tmp_path / "portfolios.csv").empty
    assert pd.read_csv(tmp_path / "validation.csv").empty

def test_unlimited_solver_keeps_study_tolerances(tmp_path):
    stocks = pd.DataFrame(
        {"company_name": ["Example"], "purchase_price": [10.0], "expected_annual_return": [.2]},
        index=pd.Index(["EX"], name="ticker"),
    )
    covariance = pd.DataFrame([[.25]], index=stocks.index, columns=stocks.index)
    params = replace(BASELINE, capital=100, max_sharpe=.6, min_stocks=1, max_stocks=1,
                     min_weight=.1, max_weight=.5, min_cash=0, max_loan=0)
    warm = pd.DataFrame({"ticker": ["EX"], "shares": [5], "long_shares": [5], "short_shares": [0]})
    progress = tmp_path / "progress.jsonl"
    result = pack(*optimize(stocks, covariance, params, replace(DEFAULT_SETTINGS, time_limit=None),
                            [warm], tmp_path / "scip.log", progress_path=progress))
    settings = json.loads(progress.read_text().splitlines()[0])
    limits = settings["scip_limits"]
    assert limits["limits/time"] >= 1e20
    assert limits["limits/nodes"] == limits["limits/totalnodes"] == limits["limits/stallnodes"] == -1
    assert limits["limits/gap"] == DEFAULT_SETTINGS.relative_gap
    assert settings["feastol"] == 1e-9
    assert result["summary"]["certified"]
    assert result["summary"]["expected_net_profit"] == pytest.approx(10)
