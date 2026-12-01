"""Assemble the certified OFAT results into a report-ready deliverable."""

import argparse
from pathlib import Path
from shutil import copy2, make_archive
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from .config import EXPERIMENTS
from .generate_plots import PARAMETERS, format_value, generate, metric_plot, save_figure
from .config import scenario
from .validation import validate_holdings
from .report import write_report
from src.baseline_model import load_inputs

HERE = Path(__file__).resolve().parent
DELIVERY = HERE / "consolidated"
ORDER = ("experiment_id", "parameter_name", "parameter_value")
TIGHTER_HIGH = {"interest_rate", "min_cash", "min_weight"}
OBJECTIVES = {
    1: "Test how the assignment's upper Sharpe limit changes the optimal return and volatility.",
    2: "Find when additional borrowing capacity is used and how much net profit it adds.",
    3: "Measure the cost of limiting the largest absolute stock position.",
    4: "Test whether more positions deliver diversification or primarily increase exposure.",
    5: "Measure the effect of financing cost on profit and borrowing.",
    6: "Estimate the opportunity cost of retaining additional cash.",
    7: "Test how the minimum position size affects allocation flexibility.",
}
TRADE_OFFS = {
    1: "Sharpe is a ratio. Assess volatility and exposure separately from the binding ratio.",
    2: "Higher usable borrowing raised expected profit and volatility in the pilot.",
    3: "Wider individual caps increased concentration, gross exposure and volatility.",
    4: "More stocks coincided with higher exposure and volatility across the tested endpoints.",
    5: "Higher interest reduced borrowing sharply between the 10% and 15% cases.",
    6: "A larger cash buffer reduced expected profit and volatility while borrowing stayed near its cap.",
    7: "Relaxing the minimum barely increased profit and slightly raised volatility.",
}


def load(root):
    baseline = pd.read_csv(root / "baseline/summary.csv").iloc[0]
    sets = {}
    for i, (parameter, values) in EXPERIMENTS.items():
        folders = sorted((root / f"{i}_{parameter}").glob("*/summary.csv"))
        if len(folders) != 1:
            raise ValueError(f"Experiment {i} must have exactly one settings set")
        path = folders[0].parent
        rows = pd.read_csv(folders[0]).sort_values("parameter_value")
        if (rows.parameter_value.tolist() != sorted(values) or
                not rows.parameter_name.eq(parameter).all() or not rows.experiment_id.eq(i).all()):
            raise ValueError(f"Experiment {i} does not match its configured scenario grid")
        if not (rows.baseline_reused.sum() == 1 and len(rows[rows.certified & rows.constraints_satisfied.eq(True)])):
            raise ValueError(f"Experiment {i} is missing its certified baseline")
        sets[i] = path, rows
    return baseline, sets


def tornado(comparison):
    ranked = comparison.sort_values("observed_profit_range_usd")
    y = np.arange(len(ranked))
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.barh(y, ranked.minimum_profit_deviation_usd, color="#b65342", label="Lowest certified profit")
    ax.barh(y, ranked.maximum_profit_deviation_usd, color="#097d76", label="Highest certified profit")
    ax.axvline(0, color="#3b4852", linewidth=1)
    labels = [f"{row.parameter_label} ({row.certified_scenarios}/{row.tested_scenarios} certified)"
              if row.certified_scenarios < row.tested_scenarios else row.parameter_label
              for row in ranked.itertuples()]
    ax.set(yticks=y, yticklabels=labels, xlabel="Change in expected annual net profit (USD)",
           title="Observed profit sensitivity across the configured ranges")
    ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.grid(axis="x", alpha=.22)
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, DELIVERY / "figures", "tornado")


def format_range(values, unit):
    return f"{format_value(min(values), unit)} to {format_value(max(values), unit)}"


def compare(sets, base):
    records = []
    for i, (_, rows) in sets.items():
        parameter, values = EXPERIMENTS[i]
        label, unit = PARAMETERS[parameter]
        good = rows.loc[rows.certified & rows.constraints_satisfied.eq(True)]
        least = good.loc[good.expected_net_profit.idxmin()]
        best = good.loc[good.expected_net_profit.idxmax()]
        low = least.expected_net_profit
        high = best.expected_net_profit
        relaxed = (good.parameter_value < least.parameter_value if parameter in TIGHTER_HIGH
                   else good.parameter_value > least.parameter_value)
        relaxed_from_baseline = (good.parameter_value < rows.baseline_value.iloc[0] if parameter in TIGHTER_HIGH
                                 else good.parameter_value > rows.baseline_value.iloc[0])
        better = bool((good.loc[relaxed_from_baseline, "expected_net_profit"] > base + .01).any())
        observed = ("flat across certified points" if high <= low + .01 else
                    "profit rose as the limit or financing term relaxed")
        records.append({
            "experiment_id": i, "parameter_name": parameter, "parameter_label": label,
            "baseline_value": rows.baseline_value.iloc[0], "tested_min": min(values), "tested_max": max(values),
            "tested_range": format_range(values, unit), "certified_scenarios": len(good),
            "tested_scenarios": len(rows), "minimum_certified_profit_usd": low,
            "minimum_profit_parameter_value": least.parameter_value,
            "maximum_certified_profit_usd": high, "maximum_profit_parameter_value": best.parameter_value,
            "minimum_profit_deviation_usd": low - base, "maximum_profit_deviation_usd": high - base,
            "observed_profit_range_usd": high - low,
            "minimum_certified_volatility": good.annual_std.min(),
            "maximum_certified_volatility": good.annual_std.max(),
            "minimum_certified_sharpe": good.sharpe_ratio.min(),
            "maximum_certified_sharpe": good.sharpe_ratio.max(),
            "minimum_certified_loan_usd": good.loan_amount.min(), "maximum_certified_loan_usd": good.loan_amount.max(),
            "minimum_gross_exposure_usd": good.gross_stock_exposure.min(),
            "maximum_gross_exposure_usd": good.gross_stock_exposure.max(),
            "main_observed_trend": observed,
            "relaxing_improved_profit_within_range": bool((good.loc[relaxed, "expected_net_profit"] > low + .01).any()),
            "relaxing_baseline_increased_certified_profit": better,
            "risk_and_financing_tradeoff": TRADE_OFFS[i],
        })
    return pd.DataFrame(records).sort_values("observed_profit_range_usd", ascending=False)


def copy_outputs(sets, baseline, sharpe_only=False):
    all_rows = []
    plan = []
    manifest = []
    for i, (path, rows) in sets.items():
        parameter, values = EXPERIMENTS[i]
        label, unit = PARAMETERS[parameter]
        name = f"{i:02d}_{parameter}"
        if i == 1 or not sharpe_only:
            destination = DELIVERY / "experiments" / name
            charts = destination / "chart_data"
            charts.mkdir(parents=True, exist_ok=True)
            copy2(path / "summary.csv", destination / "results.csv")
            copy2(path / "validation.csv", destination / "constraint_validation.csv")
            copy2(path / "monotonicity.csv", destination / "monotonicity.csv")
            weights = pd.read_csv(path / "portfolios.csv")
            if not weights.empty:
                weights[list(ORDER) + ["ticker", "position", "portfolio_weight"]].to_csv(
                    charts / "signed_weights.csv", index=False)
            chart_data = rows.assign(
                baseline_profit=baseline.expected_net_profit, baseline_volatility=baseline.annual_std,
                baseline_sharpe=baseline.sharpe_ratio, baseline_loan=baseline.loan_amount,
            )
            chart_data.to_csv(charts / "scenario_metrics.csv", index=False)
            staged_figures = (HERE / "figures" / path.parents[1].name / path.parent.name / path.name
                              if i == 2 else generate(path))
            for figure in staged_figures.glob("*"):
                figure_folder = destination / "figures"
                figure_folder.mkdir(exist_ok=True)
                copy2(figure, figure_folder / figure.name)
            if i in (1, 5):
                metric_plot(rows, "sharpe_ratio", "Exact Sharpe ratio", "ratio",
                            baseline.sharpe_ratio, destination / "figures", "exact_sharpe")
        for row in rows.itertuples():
            plan.append({
                "experiment_id": i, "parameter_name": parameter, "parameter_label": label,
                "parameter_value": row.parameter_value, "display_value": format_value(row.parameter_value, unit),
                "baseline_value": row.baseline_value, "baseline_reused": row.baseline_reused,
                "solver_status": row.solver_status, "constraints_satisfied": row.constraints_satisfied,
                "certified": row.certified,
            })
        all_rows.append(rows)
        manifest.append((i, name, len(rows), int(rows.certified.sum()),
                         int(rows.solver_status.eq("infeasible").sum()),
                         int((~rows.certified & rows.expected_net_profit.notna()).sum()),
                         int((~rows.solver_status.eq("infeasible") & rows.expected_net_profit.isna()).sum())))
    pd.DataFrame(plan).to_csv(DELIVERY / "experiment_plan_and_status.csv", index=False)
    all_rows = pd.concat(all_rows, ignore_index=True)
    all_rows.to_csv(DELIVERY / "consolidated_results.csv", index=False)
    return all_rows, manifest


def validation_summary(all_rows, sets, baseline):
    stocks, covariance = load_inputs(HERE.parent / "data/processed")
    validation = ["# Validation summary", "",
                  f"The independently reproduced Model 6 baseline earned ${baseline.expected_net_profit:,.2f}.",
                  "The study changed one configured parameter at a time with unmodified financial inputs.", "",
                  "| Experiment | Scenarios | Feasible | Certified | Infeasible | No incumbent | Monotonic bound conflicts |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, (path, rows) in sets.items():
        consistency = pd.read_csv(path / "monotonicity.csv")
        infeasible = rows.solver_status.eq("infeasible")
        feasible = rows.expected_net_profit.notna()
        audits = pd.read_csv(path / "validation.csv")
        if not audits.passed.all() or not (rows.loc[feasible, "constraints_satisfied"] == True).all():
            raise ValueError(f"Validation failed for experiment {i}")
        holdings = pd.read_csv(path / "portfolios.csv")
        for row in rows.loc[feasible].itertuples():
            frame = holdings.loc[holdings.parameter_value.eq(row.parameter_value)]
            if len(frame) != len(stocks) or not frame.ticker.is_unique:
                raise ValueError(f"Invalid portfolio shape for scenario {i}/{row.parameter_value}")
            _, recalculated, checks = validate_holdings(
                stocks, covariance, scenario(i, row.parameter_value), frame,
                row.cash, row.loan_amount, row.expected_net_profit,
            )
            if (not checks.passed.all() or abs(recalculated["annual_variance"] - row.annual_variance) > 1e-10
                    or abs(recalculated["sharpe_ratio"] - row.sharpe_ratio) > 1e-10):
                raise ValueError(f"Recalculation failed for scenario {i}/{row.parameter_value}")
        validation.append(f"| {i} | {len(rows)} | {feasible.sum()} | {rows.certified.sum()} | "
                          f"{infeasible.sum()} | {(~infeasible & ~feasible).sum()} | "
                          f"{consistency.bound_contradiction.sum()} |")
        for row in consistency.loc[consistency.finding.ne("consistent")].itertuples():
            validation.append(f"\nExperiment {i}, {row.tighter_value:g} to {row.looser_value:g} — {row.finding}.\n")
    validation.extend(["", f"Validated portfolios: {all_rows.constraints_satisfied.eq(True).sum()} of {len(all_rows)}.",
                       "Dollar feasibility tolerance is one cent. The Sharpe tolerance is 1e-8.",
                       "All results use exact covariance risk without tangent approximations.",
                       "Final verification reread every saved feasible portfolio and recalculated its metrics from the original prices, mean returns and covariance."])
    (DELIVERY / "validation_summary.md").write_text("\n".join(validation) + "\n", encoding="utf-8")


def write_plan(manifest):
    content = ["# Sensitivity plan and completion status", "",
               "Model 6 supplies the common baseline. Only the parameter in each experiment is changed.", "",
               "| ID | Parameter | Baseline | Configured values | Run | Certified | Infeasible | Gap open | No incumbent |",
               "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    from .config import BASELINE
    for i, name, count, optimal, infeasible, open_gap, missing in manifest:
        parameter, values = EXPERIMENTS[i]
        label, unit = PARAMETERS[parameter]
        display = ", ".join(format_value(value, unit) for value in values)
        content.append(f"| {i} | [{label}](experiments/{name}/results.csv) | "
                       f"{format_value(getattr(BASELINE, parameter), unit)} | {display} | {count}/{len(values)} | "
                       f"{optimal} | {infeasible} | {open_gap} | {missing} |")
    (DELIVERY / "experiment_plan.md").write_text("\n".join(content) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--sharpe-only", action="store_true")
    args = parser.parse_args()
    baseline, sets = load(args.result_root.resolve())
    if args.sharpe_only and any(not frame.certified.all() for _, frame in sets.values()):
        raise ValueError("Renewed Sharpe deliverables require certification of the full grid")
    DELIVERY.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([baseline]).to_csv(DELIVERY / "verified_baseline.csv", index=False)
    rows, plan = copy_outputs(sets, baseline, args.sharpe_only)
    comparison = compare(sets, baseline.expected_net_profit)
    comparison.to_csv(DELIVERY / "sensitivity_comparison.csv", index=False)
    comparison[["experiment_id", "parameter_label", "minimum_profit_deviation_usd",
                "maximum_profit_deviation_usd", "observed_profit_range_usd",
                "certified_scenarios", "tested_scenarios"]].to_csv(DELIVERY / "tornado_data.csv", index=False)
    tornado(comparison)
    write_plan(plan)
    validation_summary(rows, sets, baseline)
    if args.sharpe_only:
        logs = DELIVERY / "experiments/01_max_sharpe/certification_logs"
        for cap in ("0.6", "0.8", "0.9"):
            destination = logs / cap
            destination.mkdir(parents=True, exist_ok=True)
            source = sets[1][0] / "unlimited" / cap
            for name in ("scip.log", "progress.jsonl"):
                copy2(source / name, destination / name)
    write_report(DELIVERY / "sensitivity_report.md", baseline, sets, comparison, OBJECTIVES,
                 unlimited_sharpe=args.sharpe_only)
    if args.zip:
        with TemporaryDirectory(dir=HERE) as work:
            archive = Path(make_archive(str(Path(work) / "deliverables"), "zip", HERE, DELIVERY.name))
            with ZipFile(archive) as packaged:
                bad_file = packaged.testzip()
            if bad_file is not None:
                raise ValueError(f"Archive integrity check failed: {bad_file}")
            print(archive.replace(HERE / "sensitivity_analysis_deliverables.zip"))
    print(DELIVERY)


if __name__ == "__main__":
    main()
