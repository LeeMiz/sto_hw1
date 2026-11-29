"""Run the Dow Jones data preparation pipeline from the project directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars
import requests

from src.data_collection import END, PURCHASE_DATE, START, collect_universe, download_opening, download_prices
from src.data_processing import clean_prices, daily_returns, estimate, history_metrics
from src.validation import validate_common_returns, validate_covariance, validate_history, validate_universe

ROOT = Path(__file__).resolve().parent


def build_parameters(universe, raw, sessions, purchase_session, refresh):
    def collect_stock(stock):
        ticker = stock.ticker
        failures = []
        try:
            source = download_prices(raw, ticker, refresh=refresh)["Adj Close"]
            prices = clean_prices(source, sessions)
            invalid_rows = int((~source.index.isin(prices.dropna().index)).sum())
        except (ValueError, KeyError, OSError) as error:
            failures.append(f"History: {error}")
            prices = pd.Series(np.nan, index=sessions)
            invalid_rows = 0
        history_unavailable = bool(failures)
        try:
            source = download_opening(raw, ticker)["Open"]
            opening = clean_prices(source, purchase_session).iloc[0]
            if not np.isfinite(opening):
                raise ValueError("No valid opening quote on the first session")
        except (ValueError, KeyError, OSError, requests.RequestException) as error:
            failures.append(f"Opening: {error}")
            opening = np.nan
        return prices, {
            "ticker": ticker, "company_name": stock.company_name,
            "first_trading_date_2026": PURCHASE_DATE, "purchase_price": opening,
            "history_unavailable": history_unavailable,
            "invalid_provider_rows": invalid_rows, "issues": " | ".join(failures),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        stocks = list(pool.map(collect_stock, universe.itertuples(index=False)))
    prices = pd.concat([series for series, _ in stocks], axis=1)
    prices.columns = universe["ticker"].tolist()
    prices.index.name = "date"
    return prices, pd.DataFrame([row for _, row in stocks]).set_index("ticker")


def screen_candidates(parameters, prices, returns):
    unavailable = parameters.pop("history_unavailable")
    screening = []
    for ticker in parameters.index:
        metrics = history_metrics(prices[ticker], returns[ticker])
        reasons = []
        if unavailable[ticker]:
            reasons.append("Historical source unavailable")
        elif metrics["valid_daily_prices"] == 0:
            reasons.append("No valid historical prices")
        if not metrics["meets_eight_year_span"]:
            reasons.append("Historical span below eight years")
        if not metrics["meets_minimum_returns"]:
            reasons.append("Fewer than 2,016 valid daily returns")
        if pd.isna(parameters.loc[ticker, "purchase_price"]):
            reasons.append("Opening price unavailable")
        metrics["eligibility"] = "excluded" if reasons else "eligible"
        metrics["exclusion_reason"] = " | ".join(reasons)
        screening.append(metrics)
    return parameters.join(pd.DataFrame(screening, index=parameters.index))


def write_report(path, universe, parameters, common, covariance, eigenvalue, errors, returns):
    eligible = parameters.index[parameters["eligibility"] == "eligible"].tolist()
    excluded = parameters[parameters["eligibility"] != "eligible"]
    issues = [f"- {ticker} — {row.issues}" for ticker, row in parameters.iterrows() if row.issues]
    lines = [
        "# Data validation report", "",
        f"**Status** {'Incomplete' if errors else 'Passed'}", "",
        f"- Universe contains {len(universe)} unique ranked names. "
        f"Source status is `{universe.ranking_status.iloc[0]}`.",
        f"- Wayback capture is {universe.archive_capture_utc.iloc[0]}. "
        f"Retrieved {universe.retrieval_date.iloc[0]}.",
        "- Wayback CDX returned no exact captures for December 28–31, 2025. "
        "The availability queries returned December 27 at 14:43:55 UTC, "
        "which matches the replay's Memento-Datetime. See [archive evidence](slickcharts_archive_search.md).",
        f"- Historical window is {START} through {END}. "
        f"Opening prices are from the {PURCHASE_DATE} session.",
        f"- Eligible ({len(eligible)}) — {', '.join(eligible) or 'none'}.",
    ]
    lines.extend(f"- {ticker} — {row.exclusion_reason}." for ticker, row in excluded.iterrows())
    if len(common):
        lines.append(f"- {len(common):,} common daily returns from {common.index[0]:%Y-%m-%d} "
                     f"through {common.index[-1]:%Y-%m-%d}.")
    else:
        lines.append("- Common sample contains zero return observations.")
    if eigenvalue is not None:
        lines.extend([
            "- Common sample passed both the eight-year span and 2,016-return checks.",
            f"- Covariance dimensions are {len(covariance)} × {len(covariance)}. "
            f"Minimum eigenvalue is {eigenvalue:.10g}.",
            "- Date boundaries, rank order, symmetry, positive semidefiniteness and "
            "agreement of the covariance diagonal with annual variances passed.",
        ])
    lines.extend(["", "## Eligibility and sample coverage", "",
                  "| Ticker | First | Last | Years | Expected sessions | Valid prices | Valid returns | Missing | Price coverage | Eight years | 2,016 returns | Eligible | Removed by intersection | Invalid source rows |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |"])
    for ticker, row in parameters.iterrows():
        first = row.first_historical_date.strftime("%Y-%m-%d") if pd.notna(row.first_historical_date) else "—"
        last = row.last_historical_date.strftime("%Y-%m-%d") if pd.notna(row.last_historical_date) else "—"
        removed = int(row.returns_excluded_by_intersection) if pd.notna(row.returns_excluded_by_intersection) else "—"
        years = f"{row.historical_coverage_years:.2f}" if pd.notna(row.historical_coverage_years) else "—"
        coverage = f"{row.available_price_percentage:.2f}%" if pd.notna(row.available_price_percentage) else "—"
        lines.append(f"| {ticker} | {first} | {last} | {years} | {row.expected_trading_sessions} | "
                     f"{row.valid_daily_prices} | {row.valid_daily_returns} | "
                     f"{row.missing_sessions_within_history} | {coverage} | "
                     f"{row.meets_eight_year_span} | {row.meets_minimum_returns} | "
                     f"{row.eligibility} | {removed} | {row.invalid_provider_rows} |")
    extremes = returns.where(returns.abs() >= 0.30).stack().dropna().sort_index()
    lines.extend(["", "## Large daily moves", "",
                  "Absolute daily returns of at least 30% are flagged for review and retained."])
    lines.extend(f"- {date:%Y-%m-%d} {ticker} — {value:.2%}"
                 for (date, ticker), value in extremes.items())
    if errors or issues:
        lines.extend(["", "## Data or validation issues", "", *issues, *[f"- {e}" for e in errors]])
    lines.extend(["", "See [README](../README.md) for formulas, sourcing and model questions."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Download new Yahoo observations")
    args = parser.parse_args()
    raw, processed, outputs = [ROOT / name for name in ("data/raw", "data/processed", "outputs")]
    for directory in (raw, processed, outputs):
        directory.mkdir(parents=True, exist_ok=True)
    report = outputs / "data_validation_report.md"
    today = datetime.now(ZoneInfo("Asia/Jerusalem")).date().isoformat()
    try:
        universe = collect_universe(raw, today)
        validate_universe(universe)
    except (ValueError, OSError) as error:
        report.write_text(f"# Data validation report\n\n**Status** Incomplete\n\n{error}\n", encoding="utf-8")
        print(f"Universe unavailable. See {report}")
        return 1
    nyse = calendars.get_calendar("NYSE")
    sessions = nyse.schedule(START, END).index
    purchase = nyse.schedule("2026-01-01", "2026-01-07").index[:1]
    if purchase[0] != pd.Timestamp(PURCHASE_DATE):
        raise ValueError("First trading date disagrees with the NYSE calendar")
    prices, parameters = build_parameters(universe, raw, sessions, purchase, args.refresh)
    returns = daily_returns(prices)
    parameters = screen_candidates(parameters, prices, returns)
    tickers = universe["ticker"].tolist()
    eligible = parameters.index[parameters["eligibility"] == "eligible"].tolist()
    validate_history(prices, tickers)
    validate_history(returns, tickers)
    errors = []
    common = returns[eligible].dropna() if eligible else returns.iloc[:0, :0]
    parameters["returns_excluded_by_intersection"] = pd.Series(pd.NA, index=parameters.index, dtype="Int64")
    parameters.loc[eligible, "returns_excluded_by_intersection"] = (
        parameters.loc[eligible, "valid_daily_returns"] - len(common))
    eigenvalue = None
    covariance = pd.DataFrame()
    parameters["expected_annual_return"] = np.nan
    parameters["annual_standard_deviation"] = np.nan
    try:
        validate_common_returns(common)
        mean, volatility, covariance = estimate(common)
        eigenvalue = validate_covariance(covariance, eligible, volatility)
        parameters["expected_annual_return"] = mean
        parameters["annual_standard_deviation"] = volatility
    except ValueError as error:
        errors.append(str(error))
    if parameters["issues"].ne("").any():
        errors.append("Some source inputs could not be validated.")
    if not errors:
        universe.to_csv(processed / "stock_universe.csv", index=False, float_format="%.8g")
        prices.to_csv(processed / "historical_prices.csv")
        returns.to_csv(processed / "historical_returns.csv")
        common.to_csv(processed / "common_historical_returns.csv")
        parameters.to_csv(processed / "stock_parameters.csv")
        covariance.to_csv(processed / "covariance_matrix.csv", index_label="ticker")
    incomplete = write_report(report, universe, parameters, common, covariance, eigenvalue, errors, returns)
    print(f"{'Incomplete' if incomplete else 'Passed'}. See {report}")
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
