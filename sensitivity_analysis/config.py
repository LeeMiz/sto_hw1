"""Immutable baseline and one-factor scenario definitions."""

from dataclasses import dataclass, replace

from src import model6


@dataclass(frozen=True)
class Parameters:
    capital: int = model6.CAPITAL
    max_sharpe: float = 1.0
    min_stocks: int = model6.MIN_STOCKS
    max_stocks: int = model6.MAX_STOCKS
    min_weight: float = model6.MIN_INVESTMENT / model6.CAPITAL
    max_weight: float = model6.MAX_INVESTMENT / model6.CAPITAL
    min_cash: int = model6.MIN_CASH
    max_loan: int = model6.MAX_LOAN
    interest_rate: float = model6.INTEREST_RATE


@dataclass(frozen=True)
class SolverSettings:
    time_limit: float | None = model6.TIME_LIMIT
    relative_gap: float = model6.GAP_TARGET
    seed: int = 0


BASELINE = Parameters()
DEFAULT_SETTINGS = SolverSettings()
EXPERIMENTS = {
    1: ("max_sharpe", (.6, .8, .9, 1., 1.1, 1.2, 1.4)),
    2: ("max_loan", (0, 100_000, 250_000, 500_000, 750_000, 1_000_000)),
    3: ("max_weight", (.20, .30, .40, .50, .60, .70)),
    4: ("max_stocks", (4, 5, 6, 7, 8, 9, 10, 12)),
    5: ("interest_rate", (0., .025, .05, .075, .10, .15, .20)),
    6: ("min_cash", (0, 50_000, 100_000, 150_000, 200_000, 300_000)),
    7: ("min_weight", (.05, .08, .10, .12, .15, .20)),
}


def scenario(experiment, value):
    parameter, values = EXPERIMENTS[experiment]
    if value not in values:
        raise ValueError(f"{value} is outside the configured scenario grid")
    return replace(BASELINE, **{parameter: value})
