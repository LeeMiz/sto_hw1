import pandas as pd

from sensitivity_analysis.consolidate import compare


def test_tornado_range_excludes_open_gap_incumbents_and_infeasible_scenarios():
    rows = pd.DataFrame({
        "parameter_value": [.6, .8, 1., 1.4],
        "baseline_value": [1.] * 4,
        "certified": [False, False, True, True],
        "constraints_satisfied": [False, True, True, True],
        "expected_net_profit": [None, 100., 200., 250.],
        "annual_std": [None, .2, .3, .4],
        "sharpe_ratio": [None, .8, .9, 1.1],
        "loan_amount": [None, 0, 30, 50],
        "gross_stock_exposure": [None, 400, 500, 600],
    })
    summary = compare({1: (None, rows)}, 200).iloc[0]
    assert summary.certified_scenarios == 2
    assert summary.tested_scenarios == 4
    assert summary.minimum_certified_profit_usd == 200
    assert summary.maximum_certified_profit_usd == 250
    assert summary.minimum_profit_deviation_usd == 0
    assert summary.maximum_profit_deviation_usd == 50
