from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import screen_candidates
from src.data_collection import ARCHIVE, END, PURCHASE_DATE, SOURCE, START, archive_capture
from src.data_processing import clean_prices, daily_returns, estimate, history_metrics, price_coverage
from src.validation import validate_common_returns, validate_covariance, validate_history, validate_universe

ROOT = Path(__file__).resolve().parents[1]


def test_universe_requires_20_unique_ranked_stocks():
    universe = pd.DataFrame({"rank": range(1, 21),
                             "ticker": [f"X{i}" for i in range(20)],
                             "index_weight": 0.04})
    validate_universe(universe)
    with pytest.raises(ValueError, match="ranks"):
        validate_universe(universe.iloc[:-1])
    universe.loc[19, "ticker"] = "X0"
    with pytest.raises(ValueError, match="unique"):
        validate_universe(universe)


@pytest.mark.parametrize(("last", "eligible"), [("2016-01-01", True), ("2015-12-31", False)])
def test_eight_calendar_year_coverage(last, eligible):
    values = pd.Series([5, 7], index=pd.to_datetime(["2008-01-01", last]))
    assert price_coverage(values)[3] == eligible


def test_candidate_requires_both_conditions():
    dates = pd.date_range("2016-01-04", "2024-01-04", freq="B")
    prices = pd.DataFrame({"FULL": 100.0, "GAP": 100.0}, index=dates)
    prices.loc[dates[1:-1:3], "GAP"] = np.nan
    returns = daily_returns(prices)
    inputs = pd.DataFrame({"history_unavailable": False, "purchase_price": 100.0},
                          index=prices.columns)
    screened = screen_candidates(inputs, prices, returns)
    assert screened["meets_eight_year_span"].tolist() == [True, True]
    assert screened["meets_minimum_returns"].tolist() == [True, False]
    assert screened["eligibility"].tolist() == ["eligible", "excluded"]
    assert "Fewer than 2,016" in screened.loc["GAP", "exclusion_reason"]
    assert screened.loc["GAP", "missing_sessions_within_history"] == prices["GAP"].isna().sum()


def test_common_return_count_and_span_are_independent():
    dates = pd.date_range("2016-01-04", "2024-01-04", freq="B")
    enough = dates[:2015].append(dates[-1:])
    validate_common_returns(pd.DataFrame({"A": 0.01}, index=enough))
    with pytest.raises(ValueError, match="Minimum is 2,016"):
        validate_common_returns(pd.DataFrame({"A": 0.01}, index=enough.delete(1)))
    with pytest.raises(ValueError, match="do not span 8 years"):
        validate_common_returns(pd.DataFrame({"A": 0.01}, index=dates[:2016]))


@pytest.mark.parametrize("url", [
    SOURCE, "https://web.archive.org/web/20260101000000id_/" + SOURCE,
    "https://web.archive.org/web/20251231120000id_/https://www.slickcharts.com/sp500",
])
def test_ineligible_snapshot_sources_are_rejected(url):
    with pytest.raises(ValueError):
        archive_capture(url)


def test_archive_uses_utc_cutoff_and_exact_capture():
    assert archive_capture(ARCHIVE).isoformat() == "2025-12-27T14:43:55+00:00"
    cutoff = "https://web.archive.org/web/20251231235959id_/" + SOURCE
    assert archive_capture(cutoff).isoformat() == "2025-12-31T23:59:59+00:00"


def test_missing_and_invalid_prices_are_never_filled_or_bridged():
    sessions = pd.date_range("2025-01-02", periods=8, freq="B")
    quoted = pd.Series([100, 110, 0, np.inf, -5, 121, 133.1], index=sessions.delete(2))
    prices = clean_prices(quoted, sessions)
    assert prices.isna().sum() == 4
    returns = daily_returns(prices)
    np.testing.assert_allclose(returns.dropna(), [0.10, 0.10])
    assert pd.isna(returns.loc[sessions[-2]])
    metrics = history_metrics(prices, returns)
    assert metrics["expected_trading_sessions"] == 8
    assert metrics["valid_daily_prices"] == 4
    assert metrics["valid_daily_returns"] == 2
    assert metrics["missing_sessions_within_history"] == 4
    assert metrics["available_price_percentage"] == 50


@pytest.mark.parametrize("bad_date", ["1999-12-31", "2026-01-02"])
def test_out_of_window_prices_and_future_data_are_rejected(bad_date):
    sessions = pd.to_datetime([START, END])
    prices = pd.Series([100], index=pd.to_datetime([bad_date]))
    with pytest.raises(ValueError, match="Unexpected dates"):
        clean_prices(prices, sessions)
    with pytest.raises(ValueError, match="date range"):
        validate_history(prices.to_frame("X"), ["X"])


def test_return_annualization_and_covariance():
    returns = pd.DataFrame({"B": [0.01, 0.02, 0.03, 0.80], "A": [0.02, 0.04, 0.06, np.nan]})
    common = returns.dropna()
    mean, volatility, covariance = estimate(common)
    assert len(common) == 3
    np.testing.assert_allclose(mean, 252 * np.array([0.02, 0.04]))
    np.testing.assert_allclose(volatility, np.sqrt(252) * np.array([0.01, 0.02]))
    np.testing.assert_allclose(covariance, 252 * np.array([[0.0001, 0.0002], [0.0002, 0.0004]]))
    assert validate_covariance(covariance, ["B", "A"], volatility) >= -1e-10


@pytest.mark.parametrize(("data", "labels", "message"), [
    ([[1, 0], [1, 1]], ["A", "B"], "asymmetric"),
    ([[1, 2], [2, 1]], ["A", "B"], "not PSD"),
    ([[1, 0], [0, 1]], ["B", "A"], "order"),
    ([[1]], ["A"], "dimensions"),
])
def test_invalid_covariance(data, labels, message):
    covariance = pd.DataFrame(data, index=labels, columns=labels)
    with pytest.raises(ValueError, match=message):
        validate_covariance(covariance, ["A", "B"], pd.Series([1, 1], index=["A", "B"]))


def test_generated_outputs():
    processed = ROOT / "data/processed"
    universe = pd.read_csv(processed / "stock_universe.csv")
    validate_universe(universe)
    assert universe["source_url"].eq(ARCHIVE).all()
    assert universe["archive_capture_utc"].eq(archive_capture(ARCHIVE).isoformat()).all()
    tickers = universe["ticker"].tolist()
    parameters = pd.read_csv(processed / "stock_parameters.csv", index_col="ticker")
    assert parameters.index.tolist() == tickers
    assert (parameters["first_trading_date_2026"] == PURCHASE_DATE).all()
    prices, returns = [
        pd.read_csv(processed / f"historical_{kind}.csv", index_col="date", parse_dates=True)
        for kind in ("prices", "returns")
    ]
    for frame in (prices, returns):
        validate_history(frame, tickers)
    pd.testing.assert_frame_equal(returns, daily_returns(prices), rtol=1e-10, atol=1e-12)
    covariance = pd.read_csv(processed / "covariance_matrix.csv", index_col="ticker")
    eligible = parameters.query("eligibility == 'eligible'")
    common = pd.read_csv(processed / "common_historical_returns.csv", index_col="date", parse_dates=True)
    validate_history(common, eligible.index.tolist())
    validate_common_returns(common)
    pd.testing.assert_frame_equal(common, returns[eligible.index].dropna())
    mean, volatility, expected_covariance = estimate(common)
    validate_covariance(covariance, eligible.index.tolist(), eligible["annual_standard_deviation"])
    np.testing.assert_allclose(covariance, expected_covariance)
    np.testing.assert_allclose(eligible["expected_annual_return"], mean)
    np.testing.assert_allclose(eligible["annual_standard_deviation"], volatility)
    assert (eligible["purchase_price"] > 0).all()
    for ticker in tickers:
        first, last, _, enough_history = price_coverage(prices[ticker])
        assert parameters.loc[ticker, "first_historical_date"] == first.date().isoformat()
        assert parameters.loc[ticker, "last_historical_date"] == last.date().isoformat()
        metrics = history_metrics(prices[ticker], returns[ticker])
        enough_returns = metrics["meets_minimum_returns"]
        assert (ticker in eligible.index) == (enough_history and enough_returns)
        assert parameters.loc[ticker, "valid_daily_returns"] == metrics["valid_daily_returns"]
        if ticker in eligible.index:
            assert parameters.loc[ticker, "returns_excluded_by_intersection"] == returns[ticker].count() - len(common)
        opening = pd.read_csv(ROOT / "data/raw" / f"{ticker}_opening.csv")
        assert opening["Date"].tolist() == [PURCHASE_DATE]
        assert parameters.loc[ticker, "purchase_price"] == pytest.approx(opening["Open"].iloc[0])


def test_report_lists_only_observed_large_returns():
    report = (ROOT / "outputs/data_validation_report.md").read_text(encoding="utf-8")
    assert "**Status** Passed" in report
    assert "nan%" not in report
