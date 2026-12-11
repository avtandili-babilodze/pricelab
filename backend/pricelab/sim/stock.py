"""Our stock: an (s, S) reorder policy with random lead times, and the censoring it causes.

Each morning the deliveries due that day arrive (regular orders and the occasional oversized
bulk delivery), the shop records `stock_on_hand`, and the day's demand is served up to that
stock:  sales = min(demand, stock_on_hand).  In the evening, when the inventory position
(on hand + on order) is at or below the reorder point s, the shop orders up to S; the order
arrives after a lead time drawn uniformly from LEAD_TIME_DAYS.

With s = cover · d_i · mean lead time and S = s + cycle · d_i (d_i the base demand), a lower
`cover` means more stockouts. The covers per `stockout_level` were calibrated by simulation.
For `stockout_level = "none"` the policy is generous and, as a guarantee, an emergency delivery
lifts the morning stock to at least the product's largest daily demand of the whole period (plus
one), so stock never binds. The top-up depends only on the morning stock, never on that day's
demand: otherwise a low recorded stock would reveal a quiet day (a look-ahead leak).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pricelab.sim import defaults


@dataclass(frozen=True)
class StockPath:
    stock_on_hand: np.ndarray
    """Units at the start of each day, after that morning's deliveries, shape (days, products)."""
    sales: np.ndarray


def simulate_stock(
    rng: np.random.Generator,
    demand: np.ndarray,
    base_demand: np.ndarray,
    bulk_units: np.ndarray,
    level: str,
) -> StockPath:
    """Run the inventory loop over the days (vectorised across products).

    `demand` and `bulk_units` are (days, products) integer arrays; `bulk_units` are oversized
    deliveries that arrive regardless of the policy.
    """
    n_days, n = demand.shape
    policy = defaults.STOCK_POLICIES[level]
    lead_low, lead_high = defaults.LEAD_TIME_DAYS
    mean_lead = 0.5 * (lead_low + lead_high)
    reorder_point = np.ceil(policy.reorder_cover * base_demand * mean_lead)
    order_up_to = reorder_point + np.maximum(np.ceil(policy.cycle_days * base_demand), 2.0)
    lead_times = rng.integers(lead_low, lead_high + 1, (n_days, n))

    arrivals = np.zeros((n_days + lead_high + 1, n))
    on_hand = np.floor(order_up_to * rng.uniform(0.5, 1.0, n))
    on_order = np.zeros(n)
    stock = np.zeros((n_days, n))
    sales = np.zeros((n_days, n))
    columns = np.arange(n)
    floor = demand.max(axis=0) + 1.0 if level == "none" else np.zeros(n)
    for t in range(n_days):
        on_hand += arrivals[t] + bulk_units[t]
        on_order -= arrivals[t]
        on_hand = np.maximum(on_hand, floor)
        stock[t] = on_hand
        sold = np.minimum(demand[t], on_hand)
        sales[t] = sold
        on_hand -= sold
        position = on_hand + on_order
        order = np.where(position <= reorder_point, order_up_to - position, 0.0)
        ordering = order > 0
        due = t + lead_times[t, ordering]
        arrivals[due, columns[ordering]] += order[ordering]
        on_order += order
    return StockPath(stock_on_hand=stock, sales=sales)
