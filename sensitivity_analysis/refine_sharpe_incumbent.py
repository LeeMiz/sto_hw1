"""Make an auditable retry of a configured tight Sharpe scenario."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline_model import load_inputs
from .config import DEFAULT_SETTINGS, scenario
from .optimization import lot_bounds, optimize, repair_financing
from .run_experiments import HERE, ROOT, export, fingerprint, pack, save


def seed_portfolios(stocks, covariance, params, seed=2718):
    """Sample whole-share signed baskets and retain independently checked seeds."""
    rng = np.random.default_rng(seed)
    prices = stocks.purchase_price.to_numpy()
    means = stocks.expected_annual_return.to_numpy()
    matrix = covariance.to_numpy()
    minimum, maximum = lot_bounds(prices, params)
    best = []
    n = len(stocks)
    for _ in range(12):
        shape = (30_000, n)
        selected = np.argsort(rng.random(shape), axis=1)[:, :params.max_stocks]
        mask = np.zeros(shape, dtype=bool)
        np.put_along_axis(mask, selected, True, axis=1)
        lots = minimum + np.rint(rng.beta(.35, .35, size=shape) * (maximum - minimum))
        signed = lots * mask * np.where(rng.random(shape) < .55, 1, -1)
        amounts = signed * prices
        gross = amounts @ means
        risk = np.sqrt(np.einsum("ij,jk,ik->i", amounts, matrix, amounts, optimize=True))
        loan = np.maximum.reduce([np.zeros(len(gross)), amounts.sum(axis=1) + params.min_cash - params.capital,
                                  (gross - params.max_sharpe * risk) / params.interest_rate])
        valid = np.flatnonzero(loan <= params.max_loan)
        profit = gross - params.interest_rate * loan
        for j in valid[np.argsort(-profit[valid])[:3]]:
            shares = signed[j].astype(int)
            candidate = pd.DataFrame({"ticker": stocks.index, "shares": shares,
                                      "long_shares": np.maximum(shares, 0), "short_shares": np.maximum(-shares, 0)})
            checked = repair_financing(stocks, covariance, params, candidate)
            if checked is not None:
                best.append((checked[1]["expected_net_profit"], candidate))
    return [candidate for _, candidate in sorted(best, key=lambda item: item[0], reverse=True)[:8]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("value", type=float)
    parser.add_argument("--time-limit", type=float, default=120)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    params = scenario(1, args.value)
    stocks, covariance = load_inputs(ROOT / "data/processed")
    root = HERE / "results" / fingerprint()
    folders = list((root / "1_max_sharpe").iterdir())
    folder, = folders
    path = folder / f"scenario_{args.value:g}.json"
    log = folder / "solver_logs"
    out = log / f"retry_{args.value:g}.json"
    if args.merge:
        initial = json.loads(path.read_text(encoding="utf-8"))
        retry = json.loads(out.read_text(encoding="utf-8"))
        one, two = initial["summary"], retry["summary"]
        if one["certified"]:
            return
        if one["constraints_satisfied"] is not True and two["constraints_satisfied"] is not True:
            return
        use_retry = two["constraints_satisfied"] is True and (
            one["expected_net_profit"] is None or two["expected_net_profit"] >= one["expected_net_profit"])
        result = retry if use_retry else initial
        selected = result["summary"]
        upper = min(value for value in (one["objective_bound"], two["objective_bound"]) if value is not None)
        profit = selected["expected_net_profit"]
        if upper < profit - .01:
            raise ValueError("Retry bound conflicts with the best validated feasible profit")
        upper = max(upper, profit)
        baseline = pd.read_csv(root / "baseline/summary.csv").iloc[0].expected_net_profit
        selected.update({key: one[key] for key in (
            "experiment_id", "parameter_name", "parameter_value", "baseline_value", "baseline_reused")})
        selected.update(
            objective_bound=upper, absolute_gap_usd=upper-profit,
            optimality_gap=(upper-profit)/max(1, abs(profit)), profit_change_usd=profit-baseline,
            profit_change_pct=(profit-baseline)/baseline, initial_solver_status=one["solver_status"],
            retry_solver_status=two["solver_status"], total_scenario_runtime_seconds=one["runtime_seconds"]+two["runtime_seconds"],
        )
        if not use_retry and two["certified"] and abs(two["expected_net_profit"]-profit) <= .01:
            selected.update(solver_status=two["solver_status"], certified=True)
        save(log / f"initial_{args.value:g}.json", json.loads(path.read_text(encoding="utf-8")))
        save(path, result)
        export([json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("scenario_*.json")],
               folder, "max_sharpe")
    else:
        frames = seed_portfolios(stocks, covariance, params)
        settings = replace(DEFAULT_SETTINGS, time_limit=args.time_limit)
        result = pack(*optimize(stocks, covariance, params, settings, frames, log / f"retry_{args.value:g}.log"))
        save(out, result)
        print(result["summary"])


if __name__ == "__main__":
    main()
