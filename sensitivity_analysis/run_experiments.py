"""Verify the original solver, run OFAT scenarios, and checkpoint each result."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pyscipopt

from run_model6 import load_benchmark
from src import model6
from src.baseline_model import load_inputs

from .config import BASELINE, DEFAULT_SETTINGS, EXPERIMENTS, SolverSettings, scenario
from .optimization import optimize
from .validation import validate_holdings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METRICS = [
    "expected_annual_gross_profit", "annual_interest_cost", "expected_net_profit",
    "expected_annual_return", "annual_variance", "annual_std", "sharpe_ratio",
    "loan_amount", "cash", "stock_count", "long_count", "short_count",
    "gross_stock_exposure", "net_stock_exposure",
]


def fingerprint():
    paths = [ROOT / "data/processed" / f for f in ("stock_parameters.csv", "covariance_matrix.csv")]
    paths += [ROOT / "src/model6.py", *(HERE / f"{name}.py" for name in (
        "config", "optimization", "validation", "run_experiments"))]
    paths += [ROOT / "outputs" / stage / filename for stage in ("model2", "model5", "model6")
              for filename in ("portfolio_all_stocks.csv", "portfolio_summary.csv")]
    digest = hashlib.sha256(pyscipopt.__version__.encode())
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def pack(diagnostics, candidates):
    valid = [candidate for candidate in candidates if candidate[2].passed.all()]
    row = dict.fromkeys(METRICS)
    row.update(diagnostics, constraints_satisfied=None, optimality_gap=None, certified=False)
    if not valid:
        return {"summary": row, "portfolio": [], "checks": []}
    frame, metrics, checks = max(valid, key=lambda candidate: candidate[1]["expected_net_profit"])
    row.update(metrics, constraints_satisfied=True)
    upper = row["objective_bound"]
    if upper is not None:
        profit = row["expected_net_profit"]
        if upper < profit - .01:
            raise ValueError("Global upper bound is below the audited portfolio")
        row["objective_bound"] = max(profit, upper)
        row["absolute_gap_usd"] = row["objective_bound"] - profit
        row["optimality_gap"] = row["absolute_gap_usd"] / max(1, abs(profit))
        row["certified"] = bool(row["solver_status"] == "optimal" and row["absolute_gap_usd"] <= .01)
    return {"summary": row, "portfolio": frame.to_dict("records"), "checks": checks.to_dict("records")}


def verify_baseline(stocks, covariance, folder):
    path = folder / "baseline" / "verified.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    warm = load_benchmark(stocks, covariance, "model2")
    diagnostics, candidates = model6.solve(stocks, covariance, warm)
    if diagnostics["solver_status"] in ("infeasible", "unbounded", "inforunbd"):
        raise ValueError(f"Unexpected original Model 6 status: {diagnostics['solver_status']}")
    audited = [
        validate_holdings(stocks, covariance, BASELINE, p.reset_index(), s["cash"], s["loan"],
                          s["expected_annual_net_profit"])
        for p, s, checks in [warm, *candidates] if checks.passed.all()
    ]
    result = pack({
        "solver_status": diagnostics["solver_status"], "runtime_seconds": diagnostics["solver_seconds"],
        "solver_nodes": diagnostics["solver_nodes"], "warm_start_stored": diagnostics["warm_start_stored"],
        "objective_bound": diagnostics["scip_upper_bound_usd"], "sharpe_form": "original_model6_squared",
    }, audited)
    reference_path = ROOT / "outputs/model6"
    prior = pd.read_csv(reference_path / "portfolio_summary.csv").iloc[0]
    prior_holdings = pd.read_csv(reference_path / "portfolio_all_stocks.csv").set_index("ticker")
    summary = result["summary"]
    if not summary["certified"]:
        raise ValueError("Original Model 6 replay did not establish an audited optimum")
    if (abs(summary["expected_net_profit"] - prior.expected_annual_net_profit) > .01
            or abs(summary["sharpe_ratio"] - prior.sharpe_zero_risk_free_rate) > 1e-8
            or abs(summary["annual_variance"] - prior.annual_variance) > 1e-10
            or abs(summary["loan_amount"] - prior.loan) > .01
            or abs(summary["cash"] - prior.cash) > .01
            or any(prior_holdings.loc[row["ticker"], "shares"] != row["shares"] for row in result["portfolio"])):
        raise ValueError("Original Model 6 replay differs from the saved baseline")
    save(path, result)
    pd.DataFrame([summary]).to_csv(path.parent / "summary.csv", index=False)
    pd.DataFrame(result["portfolio"]).to_csv(path.parent / "portfolio.csv", index=False)
    pd.DataFrame(result["checks"]).to_csv(path.parent / "validation.csv", index=False)
    (path.parent / "solver.log").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return result


def use_baseline(params, settings):
    return params == BASELINE and settings == DEFAULT_SETTINGS


def export(results, folder, parameter):
    if not results:
        return
    rows = pd.DataFrame([item["summary"] for item in results]).sort_values("parameter_value")
    rows.to_csv(folder / "summary.csv", index=False)
    ids = ("experiment_id", "parameter_name", "parameter_value")
    for source, filename in (("portfolio", "portfolios.csv"), ("checks", "validation.csv")):
        records = [{**{key: item["summary"][key] for key in ids}, **record}
                   for item in results for record in item[source]]
        pd.DataFrame(records, columns=None if records else list(ids)).to_csv(folder / filename, index=False)
    # Iterate from tighter to looser or, for interest, from higher to lower cost.
    if parameter in ("min_cash", "min_weight", "interest_rate"):
        rows = rows.iloc[::-1]
    comparisons = []
    for i, tight in enumerate(rows.itertuples()):
        for loose in list(rows.itertuples())[i + 1:]:
            if pd.isna(tight.expected_net_profit):
                continue
            bound_contradiction = (
                (not pd.isna(loose.objective_bound) and tight.expected_net_profit > loose.objective_bound + .01)
                or loose.solver_status == "infeasible"
            )
            drop = tight.expected_net_profit - loose.expected_net_profit
            comparisons.append({
                "tighter_value": tight.parameter_value, "looser_value": loose.parameter_value,
                "observed_objective_drop_usd": drop,
                "bound_contradiction": bound_contradiction,
                "finding": ("inconsistent global bounds" if bound_contradiction else
                            "incumbent drop with open search or gap" if drop > .01 else
                            "no looser incumbent" if pd.isna(drop) else "consistent"),
            })
    pd.DataFrame(comparisons, columns=["tighter_value", "looser_value", "observed_objective_drop_usd",
                                      "bound_contradiction", "finding"]).to_csv(
        folder / "monotonicity.csv", index=False)


def run(experiment, settings, retry_open=False):
    stocks, covariance = load_inputs(ROOT / "data/processed")
    settings_id = hashlib.sha256(json.dumps(asdict(settings), sort_keys=True).encode()).hexdigest()[:10]
    root = HERE / "results" / fingerprint()
    baseline = verify_baseline(stocks, covariance, root)
    parameter, values = EXPERIMENTS[experiment]
    folder = root / f"{experiment}_{parameter}" / settings_id
    folder.mkdir(parents=True, exist_ok=True)
    log_folder = folder / "solver_logs"
    log_folder.mkdir(exist_ok=True)
    progress = {}
    for value in values:
        path = folder / f"scenario_{value:g}.json"
        if path.exists():
            progress[value] = json.loads(path.read_text(encoding="utf-8"))

    warm_starts = [pd.DataFrame(baseline["portfolio"])]
    for model in ("model5", "model2"):
        portfolio, _, _ = load_benchmark(stocks, covariance, model)
        warm_starts.append(portfolio.reset_index())
    ordered = sorted(values, reverse=parameter in ("min_cash", "min_weight", "interest_rate"))
    base_profit = baseline["summary"]["expected_net_profit"]
    for value in ordered:
        if value in progress and (not retry_open or progress[value]["summary"]["certified"]
                                  or progress[value]["summary"]["solver_status"] == "infeasible"):
            continue
        params = scenario(experiment, value)
        log = log_folder / f"scenario_{value:g}.log"
        reused = use_baseline(params, settings)
        if reused:
            result = {**baseline, "summary": {**baseline["summary"], "runtime_seconds": 0,
                                             "baseline_solver_seconds": baseline["summary"]["runtime_seconds"]}}
            log.write_text("Reused independently verified original Model 6 baseline.\n"
                           + (root / "baseline/solver.log").read_text(encoding="utf-8"), encoding="utf-8")
        else:
            frames = warm_starts + [pd.DataFrame(record["portfolio"]) for record in progress.values()
                                    if record["portfolio"]]
            result = pack(*optimize(stocks, covariance, params, settings, frames, log))
            if retry_open and value in progress:
                prior = progress[value]
                prior_profit = prior["summary"]["expected_net_profit"]
                new_profit = result["summary"]["expected_net_profit"]
                if prior_profit is not None and (new_profit is None or prior_profit > new_profit):
                    result = prior
        profit = result["summary"]["expected_net_profit"]
        change = None if profit is None else profit - base_profit
        result["summary"].update(
            experiment_id=experiment, parameter_name=parameter, parameter_value=value,
            baseline_value=getattr(BASELINE, parameter), baseline_reused=reused,
            profit_change_usd=change, profit_change_pct=None if change is None else change / base_profit,
        )
        save(folder / f"scenario_{value:g}.json", result)
        progress[value] = result
        export(list(progress.values()), folder, parameter)
    export(list(progress.values()), folder, parameter)
    print(f"PILOT_OUTPUT={folder}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=int, choices=EXPERIMENTS, required=True)
    parser.add_argument("--time-limit", type=float, default=DEFAULT_SETTINGS.time_limit)
    parser.add_argument("--gap", type=float, default=DEFAULT_SETTINGS.relative_gap)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retry-open", action="store_true")
    args = parser.parse_args()
    if args.time_limit <= 0 or args.gap < 0 or args.seed < 0:
        parser.error("Time must be positive. Gap and seed must be nonnegative.")
    run(args.experiment, SolverSettings(args.time_limit, args.gap, args.seed), args.retry_open)


if __name__ == "__main__":
    main()
