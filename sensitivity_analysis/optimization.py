"""Parameterize the Model 6 MIQCP without modifying its original solver."""

import json
from decimal import Decimal
from math import sqrt, fsum
from time import perf_counter

import numpy as np
from pyscipopt import Eventhdlr, Model, SCIP_EVENTTYPE, quicksum

from .validation import validate, validate_holdings


def lot_bounds(prices, params):
    cents = np.rint(prices * 100).astype(np.int64)
    if not np.allclose(cents, prices * 100, rtol=0, atol=1e-7):
        raise ValueError("Opening prices must use integer cents")
    minimum = int(Decimal(str(params.min_weight)) * params.capital * 100)
    maximum = int(Decimal(str(params.max_weight)) * params.capital * 100)
    return (minimum + cents - 1) // cents, maximum // cents


def repair_financing(stocks, covariance, params, frame):
    amounts = (frame.set_index("ticker").loc[stocks.index, "shares"] * stocks.purchase_price).to_numpy()
    gross = stocks.expected_annual_return.to_numpy() @ amounts
    risk_usd = sqrt(amounts @ covariance.to_numpy() @ amounts)
    needed = gross - params.max_sharpe * risk_usd
    if params.interest_rate == 0 and needed > 1e-7:
        return None
    risk_loan = needed / params.interest_rate if params.interest_rate else 0
    loan = max(0, amounts.sum() + params.min_cash - params.capital, risk_loan)
    cash = params.capital + loan - amounts.sum()
    result = validate_holdings(stocks, covariance, params, frame, cash, loan, gross - params.interest_rate * loan)
    return result if result[2].passed.all() else None


def optimize(stocks, covariance, params, settings, warm_starts, log_path, *, progress_path=None):
    prices = stocks.purchase_price.to_numpy()
    means = stocks.expected_annual_return.to_numpy()
    matrix = covariance.to_numpy()
    if np.linalg.eigvalsh(matrix)[0] <= 0:
        raise ValueError("Positive definite covariance is required")
    low, high = lot_bounds(prices, params)
    frames = list(warm_starts)
    net_budget = params.capital + params.max_loan - params.min_cash
    for frame in warm_starts:
        seed = frame.set_index("ticker").loc[stocks.index].reset_index()
        long = seed.long_shares.to_numpy()
        short = seed.short_shares.to_numpy()
        long_value = long @ prices
        if long_value > 0:
            ratio = min(1, (net_budget + short @ prices) / long_value)
            for factor in (ratio, .95 * ratio, .85 * ratio):
                scaled = np.where(long > 0, np.clip(np.floor(long * factor), low, high), 0)
                frames.append(seed.assign(long_shares=scaled, shares=scaled - short))
    candidates = [candidate for frame in frames
                  if (candidate := repair_financing(stocks, covariance, params, frame)) is not None]
    warm = max(candidates, key=lambda c: c[1]["expected_net_profit"], default=None)
    positive_warm = warm is not None and warm[1]["expected_net_profit"] > 0
    n = len(prices)
    cap = params.capital
    bound = cap * params.max_weight * fsum(sorted(abs(means))[-params.max_stocks:])
    model = Model("model6_sensitivity")
    model.setLogfile(str(log_path))
    if settings.time_limit is not None:
        model.setRealParam("limits/time", settings.time_limit)
    model.setRealParam("limits/gap", settings.relative_gap)
    model.setRealParam("numerics/feastol", 1e-9)
    model.setIntParam("randomization/randomseedshift", settings.seed)
    model.setIntParam("display/verblevel", 3)
    longs = [model.addVar(f"xl_{i}", vtype="I", ub=int(high[i])) for i in range(n)]
    shorts = [model.addVar(f"xs_{i}", vtype="I", ub=int(high[i])) for i in range(n)]
    yl = [model.addVar(f"yl_{i}", vtype="B") for i in range(n)]
    ys = [model.addVar(f"ys_{i}", vtype="B") for i in range(n)]
    w = [model.addVar(f"w_{i}", lb=-params.max_weight, ub=params.max_weight) for i in range(n)]
    cash = model.addVar("cash_weight", lb=params.min_cash / cap)
    loan = model.addVar("loan_weight", ub=params.max_loan / cap)
    net = model.addVar("net_return", lb=0 if positive_warm else -model.infinity(), ub=bound / cap)
    for i in range(n):
        model.addCons(w[i] == prices[i] / cap * (longs[i] - shorts[i]))
        model.addCons(yl[i] + ys[i] <= 1)
        for x, y in ((longs[i], yl[i]), (shorts[i], ys[i])):
            model.addCons(x >= int(low[i]) * y)
            model.addCons(x <= int(high[i]) * y)
    count = quicksum(yl + ys)
    model.addCons(count >= params.min_stocks)
    model.addCons(count <= params.max_stocks)
    model.addCons(quicksum(w) + cash == 1 + loan)
    model.addCons(net == quicksum(mi * wi for mi, wi in zip(means, w)) - params.interest_rate * loan)
    variance = quicksum(float((1 if i == j else 2) * matrix[i, j]) * w[i] * w[j]
                        for i in range(n) for j in range(i, n))
    if positive_warm:
        model.addCons(net * net <= params.max_sharpe**2 * variance, name="exact_squared_sharpe")
    else:
        # This equality preserves negative-return portfolios when no positive
        # feasible warm start has been established independently.
        sd = model.addVar("annual_volatility")
        model.addCons(sd * sd == variance)
        model.addCons(net <= params.max_sharpe * sd)
    model.setObjective(net, "maximize")
    stored = False
    if warm is not None:
        portfolio, metrics, _ = warm
        sol = model.createSol()
        for i, row in enumerate(portfolio.itertuples()):
            assignments = [(longs[i], row.long_shares), (shorts[i], row.short_shares),
                           (yl[i], row.long_shares > 0), (ys[i], row.short_shares > 0),
                           (w[i], row.portfolio_weight)]
            for var, value in assignments:
                model.setSolVal(sol, var, float(value))
        for var, value in [(cash, metrics["cash"] / cap), (loan, metrics["loan_amount"] / cap),
                           (net, metrics["expected_annual_return"])]:
            model.setSolVal(sol, var, value)
        if not positive_warm:
            model.setSolVal(sol, sd, metrics["annual_std"])
        stored = model.addSol(sol)
    started = perf_counter()
    if progress_path is not None:
        class Progress(Eventhdlr):
            last = -60

            def eventinit(self):
                self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED, self)

            def eventexit(self):
                self.model.dropEvent(SCIP_EVENTTYPE.NODESOLVED, self)

            def eventexec(self, event):
                elapsed = perf_counter() - started
                if elapsed - self.last < 30:
                    return
                self.last = elapsed
                dual = self.model.getDualbound()
                sol = self.model.getBestSol()
                record = dict(runtime_seconds=elapsed, nodes=self.model.getNNodes(),
                              objective_bound=bound if self.model.isInfinity(abs(dual))
                              else min(bound, cap * dual))
                if sol is not None:
                    values = [np.array([self.model.getSolVal(sol, v) for v in group])
                              for group in (longs, shorts, yl, ys)]
                    _, metrics, checks = validate(
                        stocks, covariance, params, *values,
                        cap * self.model.getSolVal(sol, cash),
                        cap * self.model.getSolVal(sol, loan),
                        cap * self.model.getSolVal(sol, net),
                    )
                    if checks.passed.all():
                        record["validated_objective"] = metrics["expected_net_profit"]
                with progress_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")

        stopping = {k: v for k, v in model.getParams().items() if k.startswith("limits/")}
        progress_path.write_text(json.dumps(dict(scip_limits=stopping, feastol=1e-9)) + "\n",
                                 encoding="utf-8")
        model.includeEventhdlr(Progress(), "validated_progress", "Record global bounds and validated incumbents")
    model.optimize()
    elapsed = perf_counter() - started
    for sol in model.getSols():
        values = [np.array([model.getSolVal(sol, v) for v in group]) for group in (longs, shorts, yl, ys)]
        candidates.append(validate(
            stocks, covariance, params, *values, cap * model.getSolVal(sol, cash),
            cap * model.getSolVal(sol, loan), cap * model.getSolVal(sol, net),
        ))
    dual = model.getDualbound()
    status = str(model.getStatus())
    if status == "infeasible" and any(candidate[2].passed.all() for candidate in candidates):
        raise RuntimeError("SCIP reported infeasibility despite a validated portfolio")
    return {
        "solver_status": status, "runtime_seconds": elapsed, "solver_nodes": model.getNNodes(),
        "objective_bound": None if status == "infeasible" else bound if model.isInfinity(abs(dual)) else min(bound, cap * dual),
        "warm_start_stored": stored, "sharpe_form": "squared" if positive_warm else "volatility_equality",
    }, candidates
