"""Screen price histories and calculate annualized estimates."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MINIMUM_YEARS = 8
MINIMUM_RETURNS = MINIMUM_YEARS * TRADING_DAYS


def clean_prices(values, sessions):
    if not isinstance(values.index, pd.DatetimeIndex) or values.index.has_duplicates:
        raise ValueError("Expected unique trading dates")
    if not values.index.isin(sessions).all():
        unexpected = values.index[~values.index.isin(sessions)].strftime("%Y-%m-%d")
        raise ValueError(f"Unexpected dates: {', '.join(unexpected)}")
    prices = pd.to_numeric(values, errors="coerce")
    return prices.where(np.isfinite(prices) & (prices > 0)).reindex(sessions)


def price_coverage(prices):
    first, last = prices.first_valid_index(), prices.last_valid_index()
    if first is None:
        return None, None, np.nan, False
    years = (last - first).days / 365.2425
    eligible = spans_minimum_years(first, last)
    return first, last, years, eligible


def daily_returns(prices):
    returns = prices / prices.shift(1) - 1
    return returns.where(np.isfinite(returns))


def spans_minimum_years(first, last):
    return last >= first + pd.DateOffset(years=MINIMUM_YEARS)


def history_metrics(prices, returns):
    first, last, years, meets_span = price_coverage(prices)
    expected = len(prices.loc[first:last]) if first is not None else 0
    valid_prices = int(prices.count())
    valid_returns = int(returns.count())
    return {
        "first_historical_date": first, "last_historical_date": last,
        "historical_coverage_years": years, "expected_trading_sessions": expected,
        "valid_daily_prices": valid_prices, "valid_daily_returns": valid_returns,
        "missing_sessions_within_history": expected - valid_prices,
        "available_price_percentage": 100 * valid_prices / expected if expected else np.nan,
        "meets_eight_year_span": meets_span,
        "meets_minimum_returns": valid_returns >= MINIMUM_RETURNS,
    }


def estimate(returns):
    if returns.empty or len(returns) < 2 or returns.isna().any().any():
        raise ValueError("Need at least two complete return observations")
    mean = TRADING_DAYS * returns.mean()
    covariance = TRADING_DAYS * returns.cov(ddof=1)
    volatility = np.sqrt(TRADING_DAYS) * returns.std(ddof=1)
    return mean, volatility, covariance
