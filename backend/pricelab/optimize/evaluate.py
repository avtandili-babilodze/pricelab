"""Predict a scenario's window totals from a `DemandModel`: demand, capped sales, stockout risk.

For scenario i at candidate price p_g, the model gives the expected demand μ_t of each period
(`predict_mean`). The window's total demand D is one moment-matched NB (see `stock`), and

    demand    = E[D] = Σ_t μ_t                (before the stock cap)
    sales     = E[min(D, s)]                  (s = stock at the start of the window)
    p_exceed  = P(D > s)

all computed for the point estimates or, in one call, for a whole matrix of parameter draws.
The NB size θ is the model's point estimate in every draw: the draws carry the uncertainty of
the mean, which dominates the uncertainty of window totals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from pricelab.models.demand import DemandModel
from pricelab.optimize.context import Scenario, Window, scenario_table
from pricelab.optimize.stock import capped_sales, sum_over_periods


@dataclass(frozen=True)
class Outcome:
    """Window totals with shape (S, G) for point estimates or (D, S, G) for D draws."""

    demand: np.ndarray
    sales: np.ndarray
    p_exceed: np.ndarray
    """NaN where the scenario has no stock cap."""


def evaluate(
    model: DemandModel,
    window: Window,
    scenarios: Sequence[Scenario],
    prices: np.ndarray | None = None,
    params: np.ndarray | None = None,
) -> Outcome:
    """Expected demand, expected capped sales and stockout probability per scenario and price.

    `prices` (S, G) are candidate selling prices (None: each scenario's own price, G = 1).
    `params` None uses the model's point estimates; a (D, k) matrix of draws adds a leading
    draw axis to every output.
    """
    table = scenario_table(window, scenarios, prices)
    n_scen = len(scenarios)
    n_prices = len(table) // (n_scen * len(window.dates))
    mu = np.asarray(model.predict_mean(table, params), dtype=float)
    lead = mu.shape[:-1]  # () for point estimates, (D,) for draws
    mu = mu.reshape(*lead, n_scen, n_prices, len(window.dates))

    window_demand = sum_over_periods(mu, _dispersion(model))
    stock = np.array(
        [np.nan if s.stock_on_hand is None else s.stock_on_hand for s in scenarios], dtype=float
    )[:, None]  # (S, 1): one stock level per scenario, shared by its candidate prices
    capped = capped_sales(window_demand, stock)
    return Outcome(demand=window_demand.mean, sales=capped.expected, p_exceed=capped.p_exceed)


def _dispersion(model: DemandModel) -> float | None:
    theta = model.dispersion
    if theta is None or not np.isfinite(theta) or theta <= 0:
        return None
    return float(theta)
