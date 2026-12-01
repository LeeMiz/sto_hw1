"""Generate high-resolution, status-aware OFAT figures from a result folder."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARAMETERS = {
    "max_sharpe": ("Maximum Sharpe ratio", "ratio"),
    "max_loan": ("Maximum loan amount", "usd"),
    "max_weight": ("Maximum absolute stock weight", "percentage"),
    "max_stocks": ("Maximum number of stocks", "count"),
    "interest_rate": ("Annual loan interest rate", "percentage"),
    "min_cash": ("Minimum cash balance", "usd"),
    "min_weight": ("Minimum absolute stock weight", "percentage"),
}


def format_value(value, unit):
    if unit == "usd":
        return f"${value:,.0f}"
    if unit == "percentage":
        return f"{value:.1%}"
    return f"{value:g}"


def save_figure(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(folder / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def metric_plot(data, key, title, unit, baseline_y, folder, name):
    parameter = data.parameter_name.iloc[0]
    parameter_label, xunit = PARAMETERS[parameter]
    x = data.parameter_value
    feasible = data.constraints_satisfied.eq(True) & data[key].notna()
    certified = feasible & data.certified.eq(True)
    unresolved = feasible & ~certified
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.plot(x, data[key].where(feasible), color="#90a4ae", linewidth=1.1, zorder=1)
    if certified.any():
        ax.scatter(x[certified], data.loc[certified, key], color="#097d76", label="Solver-certified optimum", zorder=3)
    if unresolved.any():
        ax.scatter(x[unresolved], data.loc[unresolved, key], facecolors="white", edgecolors="#b55c17",
                   label="Feasible, optimality unresolved", zorder=3)
    for mask, marker, label in ((data.solver_status.eq("infeasible"), "x", "Infeasible"),
                                (~feasible & ~data.solver_status.eq("infeasible"), "v", "No validated incumbent")):
        if mask.any():
            ax.scatter(x[mask], np.full(mask.sum(), .06), transform=ax.get_xaxis_transform(),
                       marker=marker, color="#9d2630", label=label)
    ax.axvline(data.baseline_value.iloc[0], linestyle="--", color="#516172", label="Baseline parameter")
    ax.axhline(baseline_y, linestyle=":", color="#516172", label="Baseline result")
    ax.set(xticks=x, xlabel=parameter_label + (" (USD)" if xunit == "usd" else ""), ylabel=title,
           title=f"{title} by {parameter_label.lower()}")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda number, _: format_value(number, xunit)))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda number, _: format_value(number, unit)))
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="best", frameon=False, fontsize=8)
    save_figure(fig, folder, name)


def composition_plot(data, portfolios, folder):
    if portfolios.empty:
        return
    parameter_label, unit = PARAMETERS[data.parameter_name.iloc[0]]
    matrix = portfolios.pivot(index="ticker", columns="parameter_value", values="portfolio_weight")
    matrix = matrix.loc[matrix.abs().max(axis=1) > 1e-8].reindex(columns=data.parameter_value)
    if matrix.empty:
        return
    fig, ax = plt.subplots(figsize=(9, max(3.8, .36 * len(matrix) + 1.5)), layout="constrained")
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#bbbbbb")
    vmax = max(.01, float(np.nanmax(abs(matrix.to_numpy()))))
    view = ax.imshow(matrix.to_numpy(), aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
    labels = []
    for row in data.itertuples():
        mark = " (baseline)" if row.parameter_value == row.baseline_value else ""
        if not row.certified and pd.notna(row.expected_net_profit):
            mark += " *"
        elif pd.isna(row.expected_net_profit):
            mark += " (infeasible)" if row.solver_status == "infeasible" else " (no incumbent)"
        labels.append(format_value(row.parameter_value, unit) + mark)
    ax.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(matrix)), yticklabels=matrix.index,
           xlabel=parameter_label, ylabel="Ticker", title="Signed portfolio weights by scenario")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.colorbar(view, ax=ax, format=ticker.PercentFormatter(1), label="Weight on initial capital")
    if any(label.endswith("*") for label in labels):
        fig.text(.01, .01, "* Validated incumbent with open optimality gap.", fontsize=8)
    save_figure(fig, folder, "signed_weights")


def count_plot(data, folder):
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for column, marker, color, title in (("long_count", "o", "#097d76", "Long"),
                                         ("short_count", "s", "#b55c17", "Short")):
        for certified, fill in ((True, color), (False, "white")):
            rows = data.loc[data[column].notna() & data.certified.eq(certified)]
            if len(rows):
                ax.scatter(rows.parameter_value, rows[column], marker=marker, edgecolors=color,
                           facecolors=fill, label=title if certified else f"{title} (open gap)")
    for mask, marker, label in ((data.solver_status.eq("infeasible"), "x", "Infeasible"),
                                (data.long_count.isna() & ~data.solver_status.eq("infeasible"),
                                 "v", "No validated incumbent")):
        if mask.any():
            ax.scatter(data.loc[mask, "parameter_value"], np.full(mask.sum(), .06),
                       transform=ax.get_xaxis_transform(), marker=marker, color="#9d2630", label=label)
    ax.axvline(data.baseline_value.iloc[0], linestyle="--", color="#516172")
    ax.set(xticks=data.parameter_value, xlabel="Maximum number of stocks", ylabel="Selected stock count",
           title="Long and short stock counts by stock limit")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.22)
    save_figure(fig, folder, "long_short_counts")


def tornado_plot(pairs, folder, relative_step):
    """Plot verified, matched relative perturbations supplied after the OFAT runs."""
    required = {"parameter_name", "relative_parameter_change", "profit_change_usd", "certified"}
    if not required.issubset(pairs.columns) or relative_step <= 0 or not pairs.certified.all():
        raise ValueError("Tornado requires matched, certified perturbations")
    negative = np.isclose(pairs.relative_parameter_change, -relative_step)
    positive = np.isclose(pairs.relative_parameter_change, relative_step)
    matched = pairs.loc[negative | positive].assign(
        side=np.where(negative[negative | positive], "Lower parameter", "Higher parameter"))
    matrix = matched.pivot(index="parameter_name", columns="side", values="profit_change_usd")
    if len(matrix) != len(PARAMETERS) or matrix.shape[1] != 2 or matrix.isna().any().any():
        raise ValueError("All seven parameters need both comparable perturbations before plotting")
    matrix = matrix.loc[matrix.abs().max(axis=1).sort_values().index]
    ax = matrix.plot.barh(figsize=(9, 5), title=f"Profit sensitivity to ±{relative_step:.0%} parameter changes")
    ax.set_xlabel("Change in expected net profit (USD)")
    ax.set_ylabel("Parameter")
    ax.axvline(0, color="#516172", linewidth=.8)
    save_figure(ax.figure, folder, "tornado")


def generate(result_folder):
    data = pd.read_csv(result_folder / "summary.csv").sort_values("parameter_value")
    baseline = pd.read_csv(result_folder.parents[1] / "baseline" / "summary.csv").iloc[0]
    folder = HERE / "figures" / result_folder.parents[1].name / result_folder.parent.name / result_folder.name
    for key, title, unit, name in [
        ("expected_net_profit", "Expected annual net profit (USD)", "usd", "net_profit"),
        ("annual_std", "Annual portfolio standard deviation", "percentage", "annual_volatility"),
    ]:
        metric_plot(data, key, title, unit, baseline[key], folder, name)
    parameter = data.parameter_name.iloc[0]
    if parameter in ("max_loan", "interest_rate"):
        metric_plot(data, "loan_amount", "Actual loan amount (USD)", "usd",
                    baseline.loan_amount, folder, "actual_loan")
    if parameter == "max_stocks":
        count_plot(data, folder)
    if parameter in ("max_loan", "min_weight", "max_weight"):
        composition_plot(data, pd.read_csv(result_folder / "portfolios.csv"), folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_folder", type=Path)
    args = parser.parse_args()
    print(generate(args.result_folder.resolve()))
