"""Continue and publish the three open Experiment 1 scenarios."""

from argparse import ArgumentParser
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pandas as pd

from .config import BASELINE, DEFAULT_SETTINGS, scenario
from .optimization import optimize
from .run_experiments import ROOT, export, load_inputs, pack, save
from .validation import validate_holdings

CAPS = (.6, .8, .9)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_protected(folder):
    manifest = read_json(folder / "unlimited/protected_sha256.json")
    for name, digest in manifest.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Protected file changed: {name}")
    return len(manifest)


def solve(folder, cap):
    value = f"{cap:g}"
    prior = read_json(folder / f"scenario_{value}.json")
    if prior["summary"]["certified"]:
        raise ValueError(f"Sharpe cap {value} is already certified")
    work = folder / "unlimited" / value
    work.mkdir(parents=True, exist_ok=True)
    stocks, covariance = load_inputs(ROOT / "data/processed")
    params = scenario(1, cap)
    frame = pd.DataFrame(prior["portfolio"])
    summary = prior["summary"]
    _, _, audit = validate_holdings(stocks, covariance, params, frame, summary["cash"],
                                    summary["loan_amount"], summary["expected_net_profit"])
    if not audit.passed.all():
        raise ValueError("Archived warm start failed independent validation")
    settings = replace(DEFAULT_SETTINGS, time_limit=None)
    result = pack(*optimize(stocks, covariance, params, settings, [frame], work / "scip.log",
                            progress_path=work / "progress.jsonl"))
    save(work / "final.json", result)


def merge(folder):
    check_protected(folder)
    baseline = read_json(folder.parents[1] / "baseline/verified.json")["summary"]["expected_net_profit"]
    stocks, covariance = load_inputs(ROOT / "data/processed")
    updates = {}
    for cap in CAPS:
        value = f"{cap:g}"
        checkpoint = folder / f"scenario_{value}.json"
        final = read_json(folder / "unlimited" / value / "final.json")
        if not final["summary"]["certified"]:
            raise ValueError(f"Sharpe cap {value} did not meet the study's certification criteria")
        summary = final["summary"]
        profit = summary["expected_net_profit"]
        _, metrics, audit = validate_holdings(
            stocks, covariance, scenario(1, cap), pd.DataFrame(final["portfolio"]),
            summary["cash"], summary["loan_amount"], profit,
        )
        if (not audit.passed.all() or abs(metrics["annual_variance"] - summary["annual_variance"]) > 1e-10
                or abs(metrics["sharpe_ratio"] - summary["sharpe_ratio"]) > 1e-10):
            raise ValueError(f"Final independent portfolio audit failed at Sharpe cap {value}")
        summary.update(experiment_id=1, parameter_name="max_sharpe", parameter_value=cap,
                       baseline_value=BASELINE.max_sharpe, baseline_reused=False, profit_change_usd=profit - baseline,
                       profit_change_pct=(profit - baseline) / baseline)
        updates[checkpoint] = final
    for checkpoint, result in updates.items():
        archive = folder / "unlimited" / f"{result['summary']['parameter_value']:g}" / "prior.json"
        if not archive.exists():
            archive.write_bytes(checkpoint.read_bytes())
        save(checkpoint, result)
    export([read_json(p) for p in sorted(folder.glob("scenario_*.json"))], folder, "max_sharpe")
    print(f"Verified {check_protected(folder)} protected files by SHA-256")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--cap", type=float, choices=CAPS)
    actions.add_argument("--merge", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.merge:
        merge(args.folder)
    elif args.verify:
        print(f"Verified {check_protected(args.folder)} protected files by SHA-256")
    else:
        solve(args.folder, args.cap)


if __name__ == "__main__":
    main()
