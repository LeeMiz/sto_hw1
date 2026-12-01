# Reproduce report figures from the archived scenario tables.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sensitivity_analysis.consolidate import tornado
from sensitivity_analysis import consolidate
from sensitivity_analysis.generate_plots import metric_plot

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/sensitivity"


def main(destination):
    destination.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(DATA / "consolidated_results.csv")
    checkpoints = pd.read_csv(DATA / "sharpe_report_checkpoints.csv")
    x = np.arange(len(checkpoints))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for offset, label, profit, upper in (
        (-.19, "Original run", "original_profit", "original_upper_bound"),
        (.19, "Unlimited run checkpoint", "checkpoint_profit", "checkpoint_upper_bound"),
    ):
        ax.bar(x + offset, 100 * (checkpoints[upper] - checkpoints[profit]) / checkpoints[profit],
               .38, label=label)
    ax.set(xticks=x, xticklabels=checkpoints.sharpe_cap, xlabel="Maximum Sharpe ratio",
           ylabel="Relative optimality gap (%)")
    ax.legend(frameon=False)
    fig.savefig(destination / "sharpe_optimality_gaps.png", dpi=210)
    plt.close(fig)

    rows = results.loc[results.parameter_name.eq("max_sharpe") & results.certified]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(rows.parameter_value, rows.expected_net_profit / 1000, "o-", label="Certified optimum")
    ax.errorbar(checkpoints.sharpe_cap, checkpoints.checkpoint_profit / 1000,
                yerr=[np.zeros(len(checkpoints)),
                      (checkpoints.checkpoint_upper_bound - checkpoints.checkpoint_profit) / 1000],
                fmt="o", capsize=3, label="Validated incumbent to global upper bound")
    ax.set(xlabel="Maximum Sharpe ratio", ylabel="Expected annual net profit (thousand USD)")
    ax.legend(frameon=False)
    fig.savefig(destination / "sharpe_profit_and_bounds.png", dpi=210)
    plt.close(fig)

    plots = {
        "max_loan": ("expected_net_profit", "annual_std"),
        "max_weight": ("expected_net_profit", "annual_std"),
        "max_stocks": ("expected_net_profit", "annual_std"),
        "interest_rate": ("expected_net_profit", "loan_amount"),
        "min_cash": ("expected_net_profit",),
        "min_weight": ("expected_net_profit",),
    }
    labels = {"expected_net_profit": ("Expected annual net profit (USD)", "usd"),
              "annual_std": ("Annual portfolio standard deviation", "percentage"),
              "loan_amount": ("Actual loan amount (USD)", "usd")}
    for parameter, keys in plots.items():
        scenario = results.loc[results.parameter_name.eq(parameter)]
        baseline = scenario.loc[scenario.baseline_reused].iloc[0]
        for key in keys:
            label, unit = labels[key]
            metric_plot(scenario, key, label, unit, baseline[key], destination, f"{parameter}_{key}")
    consolidate.DELIVERY = destination / "comparison"
    tornado(pd.read_csv(DATA / "sensitivity_comparison.csv"))


if __name__ == "__main__":
    main(ROOT / "outputs/report_figure_replay")
