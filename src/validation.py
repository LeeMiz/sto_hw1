"""Check the universe, time window, ticker order and covariance invariants."""

import numpy as np
import pandas as pd

from .data_collection import END, START
from .data_processing import MINIMUM_RETURNS, MINIMUM_YEARS, spans_minimum_years


def validate_common_returns(common):
    issues = []
    if common.shape[1] == 0 or len(common) < MINIMUM_RETURNS:
        issues.append(f"Common sample has {len(common):,} returns. Minimum is {MINIMUM_RETURNS:,}.")
    if common.empty or not spans_minimum_years(common.index.min(), common.index.max()):
        issues.append(f"Common return dates do not span {MINIMUM_YEARS} years.")
    if issues:
        raise ValueError(" ".join(issues))


def validate_universe(universe):
    if universe["rank"].tolist() != list(range(1, 21)) or not universe["ticker"].is_unique:
        raise ValueError("Expected ranks 1 through 20 and unique tickers")
    if (not universe["ticker"].str.fullmatch(r"[A-Z][A-Z0-9.-]*").all()
            or not universe["index_weight"].between(0, 1, inclusive="neither").all()):
        raise ValueError("Invalid Slickcharts ticker or weight")


def validate_covariance(covariance, tickers, volatility):
    if (covariance.shape != (len(tickers), len(tickers))
            or covariance.columns.tolist() != tickers
            or covariance.index.tolist() != tickers
            or volatility.index.tolist() != tickers):
        raise ValueError("Covariance dimensions or ticker order mismatch")
    matrix = covariance.to_numpy()
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12):
        raise ValueError("Covariance is non-finite or asymmetric")
    minimum_eigenvalue = np.linalg.eigvalsh(matrix).min()
    if minimum_eigenvalue < -1e-10:
        raise ValueError(f"Covariance is not PSD (minimum eigenvalue {minimum_eigenvalue:g})")
    if not np.allclose(np.diag(matrix), volatility.to_numpy() ** 2, rtol=1e-10, atol=1e-12):
        raise ValueError("Covariance diagonal does not match annual variances")
    return minimum_eigenvalue


def validate_history(frame, tickers):
    if frame.columns.tolist() != tickers:
        raise ValueError("Inconsistent historical ticker order")
    if (frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing
            or frame.index.min() < pd.Timestamp(START)
            or frame.index.max() > pd.Timestamp(END)):
        raise ValueError("Invalid history date range, order or duplicates")
