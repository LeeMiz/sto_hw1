"""Write the interpretation chapter using the checked experiment results."""

import pandas as pd

from .config import EXPERIMENTS
from .generate_plots import PARAMETERS, format_value


def write_report(path, baseline, sets, comparison, objectives, *, unlimited_sharpe=False):
    def money(value):
        return f"${value:,.2f}"

    def at(experiment, value):
        rows = sets[experiment][1]
        return rows.loc[rows.parameter_value.eq(value)].iloc[0]

    def result(row):
        if pd.isna(row.expected_net_profit):
            return ("proven infeasible" if row.solver_status == "infeasible"
                    else f"no validated incumbent ({row.solver_status})")
        status = "" if row.certified else f" (validated incumbent, {row.solver_status})"
        return (f"{money(row.expected_net_profit)} net profit with {row.annual_std:.2%} "
                f"volatility and Sharpe {row.sharpe_ratio:.4f}{status}")

    low_sharpe, high_sharpe = at(1, .6), at(1, 1.4)
    low_sharpe_bound = (f" The global upper bound at 0.6 is {money(low_sharpe.objective_bound)}."
                       if not low_sharpe.certified and pd.notna(low_sharpe.objective_bound) else "")
    if pd.notna(low_sharpe.annual_std) and low_sharpe.annual_std > baseline.annual_std:
        low_vol = "The tighter 0.6 limit produced a more volatile validated portfolio than the baseline."
    else:
        low_vol = "The upper Sharpe limit is a bound on a ratio. Compare volatility separately before treating a lower limit as a risk control."
    at_eight = at(1, .8)
    if pd.notna(at_eight.annual_std):
        low_vol += f" The validated 0.8 portfolio had {at_eight.annual_std:.2%} volatility."
    narrative = {
        1: (
            f"The 0.6 limit gave {result(low_sharpe)}.{low_sharpe_bound} "
            f"The 1.4 limit gave {result(high_sharpe)}.",
            low_vol,
            "Retain the assignment definition. Any practical risk recommendation should discuss volatility and exposure alongside the ratio.",
        ),
        2: (
            f"The zero and $100,000 caps gave the same {result(at(2, 0))}. "
            f"At the highest tested cap the outcome was {result(at(2, 1_000_000))}.",
            "At $100,000 the solver borrowed nothing. From the $250,000 cap upward, it used nearly all available borrowing, and volatility rose as the cap increased. The highest two caps selected six longs and two shorts.",
            "Retain $500,000 as the reference. The additional expected profit at higher caps comes with materially higher volatility and more debt. The tested upper caps show no saturation.",
        ),
        3: (
            f"At a 20% maximum position the result was {result(at(3, .2))}. "
            f"At 70% it was {result(at(3, .7))}.",
            "The 20% cap selected seven longs and no shorts. Raising the cap increased both volatility and gross exposure, making position size a material risk lever in this model.",
            "Retain 50% as a compromise for the assignment. A tighter cap reduces volatility in these runs, with a substantial expected-profit cost. A wider cap increases concentration.",
        ),
        4: (
            f"A cap of four produced {result(at(4, 4))}. "
            f"A cap of twelve produced {result(at(4, 12))}.",
            f"Gross exposure rose from {money(at(4, 4).gross_stock_exposure)} to "
            f"{money(at(4, 12).gross_stock_exposure)}. More names coincided with higher volatility, so the extra names did not lower overall portfolio risk.",
            "Retain eight unless the report explicitly discusses the greater allowed gross exposure at higher counts. Stock count alone provides an incomplete diversification measure.",
        ),
        5: (
            f"At zero interest the result was {result(at(5, 0))}. "
            f"At 20% it was {result(at(5, .20))}.",
            f"The loan stayed near $500,000 through the 10% tested rate and fell to "
            f"{money(at(5, .15).loan_amount)} at both 15% and 20%. The break occurs between those tested values.",
            "Retain the 5% contractual assumption for the assignment. The 10%–15% interval warrants attention when discussing financing sensitivity because borrowing changed materially there.",
        ),
        6: (
            f"With no minimum cash the result was {result(at(6, 0))}. "
            f"With a $300,000 minimum it was {result(at(6, 300_000))}.",
            "Cash was at the required floor within numerical tolerance throughout the grid. A higher floor lowered net profit and volatility, while borrowing remained near the cap.",
            "Retain a positive liquidity floor. Removing it raised expected profit but used essentially all cash, and this model values no operational benefit of liquidity.",
        ),
        7: (
            f"The 5%, 8% and 10% floors attained the same profit, with "
            f"{result(at(7, .05))} at 5%. The 20% floor gave {result(at(7, .20))}.",
            "The optimal count stayed at eight. Moving below the 12% floor raised expected profit by about $339 at the tested points, with a slight increase in volatility.",
            "Retain 12%. The incremental profit from smaller minimum positions was minor relative to the changes found for maximum position weight and borrowing.",
        ),
    }
    base = baseline.expected_net_profit
    text = [
        "# Portfolio sensitivity analysis", "",
        f"**Verified Model 6 baseline:** {money(base)} expected annual net profit, "
        f"{baseline.annual_std:.4%} volatility, Sharpe {baseline.sharpe_ratio:.6f}, "
        f"and {money(baseline.loan_amount)} borrowed.", "",
        "The seven experiments each change one parameter of the full exact Model 6. "
        "Financial data and other limits are fixed. Profit is net of annual loan interest. "
        "The conclusions describe this estimated academic model and the tested points.", "",
        "[Experiment plan](experiment_plan.md) · [All scenario results](consolidated_results.csv) · "
        "[Validation summary](validation_summary.md)", "",
    ]
    for i, (parameter, values) in EXPERIMENTS.items():
        label, unit = PARAMETERS[parameter]
        name = f"{i:02d}_{parameter}"
        result_rows = sets[i][1]
        observed, meaning, recommendation = narrative[i]
        design = ", ".join(format_value(v, unit) for v in values)
        text.extend([f"## {i}. {label}", "",
                     f"**Question and design.** {objectives[i]} Values tested were {design}.", "",
                     f"**Finding.** {observed} {meaning}", "",
                     f"**Recommendation.** {recommendation}", ""])
        uncertified = result_rows.loc[~result_rows.certified]
        if len(uncertified):
            notes = []
            for row in uncertified.itertuples():
                bound = "unavailable" if pd.isna(row.objective_bound) else money(row.objective_bound)
                gap = "unavailable" if pd.isna(row.optimality_gap) else f"{row.optimality_gap:.6%}"
                notes.append(f"{format_value(row.parameter_value, unit)} — {row.solver_status}, "
                             f"upper bound {bound}, gap {gap}")
            text.extend(["**Solver qualification.** " + ". ".join(notes) + ".", ""])
        if i == 1 and unlimited_sharpe:
            text.extend([
                "The original solver runs allowed 300 seconds per scenario, with a separate "
                "120-second retry for 0.6. The three open scenarios were restarted from independently "
                "validated portfolios without time or node limits. The table gives the runtime for "
                "each new solve. Solver feasibility tolerance was 1e-9 and the relative gap target was 1e-6.",
                "",
                "| Sharpe cap | Net profit | Global upper bound | Relative gap | Runtime (s) | SCIP status |",
                "| ---: | ---: | ---: | ---: | ---: | --- |",
            ])
            for cap in (.6, .8, .9):
                row = at(1, cap)
                text.append(
                    f"| [{cap:g}](experiments/{name}/certification_logs/{cap:g}/scip.log) "
                    f"| {money(row.expected_net_profit)} | {money(row.objective_bound)} "
                    f"| {row.optimality_gap:.9%} | {row.runtime_seconds:,.2f} | {row.solver_status} |"
                )
            text.append("")
        text.extend([f"[Profit figure](experiments/{name}/figures/net_profit.png) · "
                     f"[Volatility figure](experiments/{name}/figures/annual_volatility.png) · "
                     f"[Scenario table](experiments/{name}/results.csv)", ""])
    strongest, weakest = comparison.iloc[0], comparison.iloc[-1]
    complete = comparison.loc[comparison.certified_scenarios.eq(comparison.tested_scenarios)]
    if len(complete) and weakest.certified_scenarios < weakest.tested_scenarios:
        smallest = (
            f"Among experiments with every point certified, **{complete.iloc[-1].parameter_label}** has the "
            f"smallest range ({money(complete.iloc[-1].observed_profit_range_usd)}). "
            f"**{weakest.parameter_label}** has a flat certified subset. Its unresolved cases prevent "
            "a conclusion about the full configured range."
        )
    else:
        smallest = (f"**{weakest.parameter_label}** shows the smallest "
                    f"({money(weakest.observed_profit_range_usd)}).")
    text.extend(["## Comparison across the tested ranges", "",
                 f"**{strongest.parameter_label}** shows the largest solver-certified profit range "
                 f"({money(strongest.observed_profit_range_usd)}). {smallest}", "",
                 "The Tornado Chart uses certified minima and maxima. An open-gap or infeasible scenario "
                 "does not contribute to either extreme. The ranking depends on the tested ranges and "
                 "certificate coverage, so it is neither absolute nor range-independent.", "",
                 "Retain the original limits for the assignment comparison. Maximum position size and "
                 "borrowing capacity deserve the most attention when discussing risk and financing. "
                 "A higher expected-profit result is insufficient on its own to justify larger short-financed "
                 "gross exposure or a lower cash buffer. No modeled margin or short-borrow fee offsets those exposures.", "",
                 "[Tornado Chart](figures/tornado.png) · [Source data](tornado_data.csv) · "
                 "[Consolidated comparison](sensitivity_comparison.csv)", ""])
    path.write_text("\n".join(text), encoding="utf-8")
