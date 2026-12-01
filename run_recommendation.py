"""Exact epsilon-constraint analysis for the saved Model 6 and 7 portfolios."""
from csv import DictReader
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import json
import math

import numpy as np
import pandas as pd
from pyscipopt import Model, quicksum

from sensitivity_analysis.config import BASELINE
from sensitivity_analysis.optimization import lot_bounds
from sensitivity_analysis.run_experiments import load_inputs, save
from sensitivity_analysis.validation import validate_holdings

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/recommendation_replay"
STOCKS, COV = load_inputs(ROOT / "data/processed")
PRICE = STOCKS.purchase_price.to_numpy()
MEAN = STOCKS.expected_annual_return.to_numpy()
SIGMA = COV.to_numpy()
CAPITAL = BASELINE.capital
REF = {}
SEEDS = []
for number in (6,):
    source = ROOT / "outputs" / f"model{number}"
    with (source / "portfolio_summary.csv").open(encoding="utf-8", newline="") as checkpoint:
        row = next(DictReader(checkpoint))
    frame = pd.read_csv(source / "portfolio_all_stocks.csv").set_index("ticker").loc[STOCKS.index].reset_index()
    profit = float(row["expected_annual_net_profit" if number == 6 else "expected_net_profit"])
    loan = float(row["loan" if number == 6 else "loan_amount"])
    audit = validate_holdings(STOCKS, COV, BASELINE, frame, float(row["cash"]), loan, profit)
    if not audit[2].passed.all():
        raise ValueError(f"Model {number} reference failed its independent audit")
    REF[number] = (float(profit), float(row["annual_standard_deviation" if number == 6 else "annual_std"]), audit)
    SEEDS.append(frame.shares.to_numpy(dtype=int))
assert np.linalg.eigvalsh(SIGMA)[0] > 0

# Cents and the archived Sharpe tolerance govern the independent audit.
PROFIT_TOL = .01
RISK_TOL = 1e-8


def evaluate(shares, loan, params, floor, ceiling):
    amounts = PRICE * shares
    profit = math.fsum(amounts * MEAN) - params.interest_rate * loan
    cash = CAPITAL + loan - math.fsum(amounts)
    frame = pd.DataFrame(dict(ticker=STOCKS.index, long_shares=np.maximum(shares, 0),
                              short_shares=np.maximum(-shares, 0)))
    portfolio, metrics, checks = validate_holdings(
        STOCKS, COV, params, frame, cash, loan, profit)
    checks.loc[len(checks)] = ("epsilon_profit_floor", profit,
                               floor is None or profit >= floor - PROFIT_TOL)
    sd = metrics["annual_std"]
    checks.loc[len(checks)] = ("epsilon_volatility_ceiling", sd,
                               ceiling is None or sd <= ceiling + RISK_TOL)
    return portfolio, metrics, checks


def scaled_seeds(params, floor, ceiling):
    lower, upper = lot_bounds(PRICE, params)
    options = []
    for seed in SEEDS:
        for multiplier in np.linspace(.65, 1.10, 181):
            x = np.sign(seed) * np.where(seed, np.clip(np.rint(abs(seed) * multiplier), lower, upper), 0)
            amounts = PRICE * x
            gross = MEAN @ amounts
            sigma = math.sqrt(amounts @ SIGMA @ amounts)
            loan = max(0., amounts.sum() + params.min_cash - CAPITAL,
                       (gross - params.max_sharpe * sigma) / params.interest_rate)
            if (loan > params.max_loan or (floor is not None and gross - .05 * loan < floor - 1e-6)
                    or (ceiling is not None and sigma > CAPITAL * ceiling + 1e-6)
                    or not params.min_stocks <= np.count_nonzero(x) <= params.max_stocks):
                continue
            options.append((sigma if floor is not None else -(gross - .05 * loan), x, loan))
    return sorted(options, key=lambda item: item[0])[:8]


def solve(key, params, ref, risk_objective, *, convex_bound=False, risk_ceiling=None):
    path = OUT / key
    path.mkdir(parents=True, exist_ok=True)
    filename = path / "result.json"
    if filename.exists():
        saved = json.loads(filename.read_text(encoding="utf-8"))
        if saved["portfolio"]:
            SEEDS.append(np.array([row["shares"] for row in saved["portfolio"]], dtype=int))
        return saved
    rp, rs, _ = REF[ref]
    floor, ceiling = (rp, None) if risk_objective else (None, rs if risk_ceiling is None else risk_ceiling)
    model = Model(key)
    model.setLogfile(str(path / "scip.log"))
    model.setRealParam("numerics/feastol", 1e-9)
    model.setRealParam("limits/gap", 1e-6)
    model.setIntParam("display/verblevel", 3)
    settings = {k: model.getParam(k) for k in (
        "limits/time", "limits/softtime", "limits/nodes", "limits/totalnodes", "limits/stallnodes",
        "limits/gap", "numerics/feastol")}
    save(path / "settings.json", settings)
    low, high = lot_bounds(PRICE, params)
    n = len(PRICE)
    longs = [model.addVar(f"long_{i}", vtype="I", ub=int(high[i])) for i in range(n)]
    shorts = [model.addVar(f"short_{i}", vtype="I", ub=int(high[i])) for i in range(n)]
    yl = [model.addVar(f"choose_long_{i}", vtype="B") for i in range(n)]
    ys = [model.addVar(f"choose_short_{i}", vtype="B") for i in range(n)]
    w = [model.addVar(f"weight_{i}", lb=-params.max_weight, ub=params.max_weight) for i in range(n)]
    cash = model.addVar("cash", lb=params.min_cash / CAPITAL)
    loan = model.addVar("loan", ub=params.max_loan / CAPITAL)
    baseline_cap = REF[6][0] / CAPITAL if params == BASELINE else model.infinity()
    risk_profit_cap = params.max_sharpe * ceiling if ceiling is not None else model.infinity()
    net = model.addVar("net_return", lb=rp / CAPITAL if risk_objective else 0,
                       ub=min(baseline_cap, risk_profit_cap))
    for i in range(n):
        model.addCons(w[i] == PRICE[i] / CAPITAL * (longs[i] - shorts[i]))
        model.addCons(yl[i] + ys[i] <= 1)
        for x, y in ((longs[i], yl[i]), (shorts[i], ys[i])):
            model.addCons(x >= int(low[i]) * y)
            model.addCons(x <= int(high[i]) * y)
    count = quicksum(yl + ys)
    model.addCons(count >= params.min_stocks)
    model.addCons(count <= params.max_stocks)
    model.addCons(quicksum(w) + cash == 1 + loan)
    model.addCons(net == quicksum(float(mu) * wi for mu, wi in zip(MEAN, w)) - .05 * loan)
    variance = quicksum(float((1 if i == j else 2) * SIGMA[i, j]) * w[i] * w[j]
                        for i in range(n) for j in range(i, n))
    if not convex_bound:
        model.addCons(net * net <= params.max_sharpe**2 * variance)
    if risk_objective:
        objective = model.addVar("variance_epigraph", lb=(rp / CAPITAL / params.max_sharpe)**2)
        model.addCons(variance <= objective)
        model.setObjective(objective, "minimize")
    else:
        model.addCons(variance <= ceiling**2)
        model.setObjective(net, "maximize")

    candidates = []
    for _, x, borrowed in scaled_seeds(params, floor, ceiling):
        portfolio, metrics, checks = evaluate(x.astype(int), borrowed, params, floor, ceiling)
        if not checks.passed.all():
            continue
        candidates.append((portfolio, metrics, checks))
        sol = model.createSol()
        for i in range(n):
            for var, value in ((longs[i], max(x[i], 0)), (shorts[i], max(-x[i], 0)),
                               (yl[i], x[i] > 0), (ys[i], x[i] < 0), (w[i], x[i] * PRICE[i] / CAPITAL)):
                model.setSolVal(sol, var, float(value))
        model.setSolVal(sol, cash, metrics["cash"] / CAPITAL)
        model.setSolVal(sol, loan, borrowed / CAPITAL)
        model.setSolVal(sol, net, metrics["expected_annual_return"])
        if risk_objective:
            model.setSolVal(sol, objective, metrics["annual_variance"])
        model.addSol(sol)
    print(f"Starting {key} with {len(candidates)} validated starts", flush=True)
    started = perf_counter()
    model.optimize()
    seconds = perf_counter() - started
    for sol in model.getSols():
        x = np.array([model.getSolVal(sol, l) - model.getSolVal(sol, s)
                      for l, s in zip(longs, shorts)])
        if np.max(abs(x - np.rint(x))) > 1e-6:
            continue
        candidate = evaluate(np.rint(x).astype(int), CAPITAL * model.getSolVal(sol, loan), params, floor, ceiling)
        if candidate[2].passed.all():
            candidates.append(candidate)
    metric = "annual_variance" if risk_objective else "expected_net_profit"
    sign = 1 if risk_objective else -1
    status = str(model.getStatus())
    dual = model.getDualbound() * (1 if risk_objective else CAPITAL)
    if model.isInfinity(abs(model.getDualbound())):
        dual = None
    result = dict(key=key, parameters=asdict(params), reference=ref, objective=metric, profit_floor=floor,
                  volatility_ceiling=ceiling, runtime_seconds=seconds, status=status, bound=dual,
                  nodes=model.getNTotalNodes(), convex_bound=convex_bound, objective_value=None, relative_gap=None,
                  absolute_gap=None, certified=False, metrics={}, portfolio=[], checks=[], original_checks=[])
    if candidates:
        portfolio, metrics, checks = min(candidates, key=lambda c: sign * c[1][metric])
        value = metrics[metric]
        gap = None if dual is None else abs(value - dual)
        relative = None if gap is None else gap / abs(value)
        _, _, original = evaluate(portfolio.shares.to_numpy(), metrics["loan_amount"], BASELINE, floor, ceiling)
        result.update(metrics=metrics, portfolio=portfolio.to_dict("records"), checks=checks.to_dict("records"),
                      original_checks=original.to_dict("records"), objective_value=value, absolute_gap=gap,
                      relative_gap=relative, certified=status in {"optimal", "gaplimit"} and
                      relative is not None and relative <= 1.00001e-6)
        SEEDS.append(portfolio.shares.to_numpy())
    save(filename, json.loads(json.dumps(result, default=lambda x: x.item())))
    print(f"{key}: {status}, {seconds:.2f} s, bound {dual}, verified {result['objective_value']}", flush=True)
    return result


def main():
    from dataclasses import replace
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--solve", action="store_true", help="Re-optimize after verifying the saved results.")
    args = parser.parse_args()
    params = replace(BASELINE, max_sharpe=1.1, max_weight=.60)
    folder = ROOT / "results/recommendation"
    summary = pd.read_csv(folder / "summary.csv").iloc[0]
    holdings = pd.read_csv(folder / "holdings.csv").set_index("ticker").loc[STOCKS.index]
    _, metrics, checks = evaluate(holdings.shares.to_numpy(), summary.loan_amount, params, None, REF[6][1])
    if not checks.passed.all() or abs(metrics["expected_net_profit"] - summary.expected_net_profit) > .01:
        raise ValueError("Reported recommendation failed independent validation")
    print(f"Validated reported recommendation with expected net profit {metrics['expected_net_profit']:.2f} USD")
    if args.solve:
        SEEDS.append(holdings.shares.to_numpy())
        solve("B_measured", params, 6, False)

if __name__ == "__main__":
    main()
