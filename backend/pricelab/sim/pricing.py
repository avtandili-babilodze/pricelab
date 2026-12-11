"""Price paths of our shop and the competitors (PLAN section 6, pricing behaviour items 1-5).

All arrays are (days, products). Our regular price is

    R_it = p̄_i · exp(τ · k_it + γ · u_it),

with k_it the log supplier-cost deviation (piecewise constant, the instrument), τ the cost
pass-through and γ = PRICE_REACTION · price_endogeneity the reaction to the demand shock u_it
(raise when demand is strong, cut when it is weak). The selling price is R_it · (1 - D_it) with
D_it the deepest active discount among seasonal event discounts, clearance after an oversized
delivery and short random promotions. All discount triggers are independent of u, so with
price_endogeneity = 0 the price is independent of the demand shock.

Competitors never react to our price: followers copy the *leaders'* discounts with a lag. That
keeps the competitor price exogenous in our demand equation (an assumption stated in the docs).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricelab.retail_calendar import event_spans
from pricelab.schema import CompetitorConfig
from pricelab.sim import defaults
from pricelab.sim.catalogue import Catalogue, round_price

# --------------------------------------------------------------------------- generic processes


def piecewise_levels(
    rng: np.random.Generator, n_days: int, n_series: int, rate: float, sd: float
) -> np.ndarray:
    """Piecewise-constant N(0, sd²) levels that jump to a fresh draw with daily probability
    `rate`: a persistent shock with mean spell length 1 / rate days."""
    jumps = rng.random((n_days, n_series)) < rate
    jumps[0] = True
    draws = rng.normal(0.0, sd, (n_days, n_series))
    last_jump = np.maximum.accumulate(np.where(jumps, np.arange(n_days)[:, None], 0), axis=0)
    return np.take_along_axis(draws, last_jump, axis=0)


def random_spells(
    rng: np.random.Generator, n_days: int, n_series: int, spec: defaults.SpellSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Random discount spells. Returns (depth of the deepest active spell, start-day mask)."""
    starts = rng.random((n_days, n_series)) < spec.rate
    length = rng.integers(spec.min_days, spec.max_days + 1, (n_days, n_series))
    depth = rng.uniform(spec.depth_low, spec.depth_high, (n_days, n_series))
    active = np.zeros((n_days, n_series))
    for lag in range(spec.max_days):
        live = starts[: n_days - lag] & (length[: n_days - lag] > lag)
        active[lag:] = np.maximum(active[lag:], np.where(live, depth[: n_days - lag], 0.0))
    return active, starts


def markov_in_stock(
    rng: np.random.Generator, n_days: int, n_series: int, out_rate: float, spell_days: float
) -> np.ndarray:
    """Two-state Markov chain of availability with stationary out-of-stock share `out_rate`
    and mean out-of-stock spell `spell_days`: persistent spells, not daily coin flips."""
    in_stock = np.ones((n_days, n_series), dtype=bool)
    if out_rate <= 0.0:
        return in_stock
    back_in = 1.0 / spell_days
    go_out = back_in * out_rate / (1.0 - out_rate)
    state = rng.random(n_series) >= out_rate
    uniforms = rng.random((n_days, n_series))
    for t in range(n_days):
        in_stock[t] = state
        state = np.where(state, uniforms[t] >= go_out, uniforms[t] < back_in)
    return in_stock


# --------------------------------------------------------------------------- event discounts


@dataclass(frozen=True)
class EventWindow:
    key: str
    start: int
    """First day index (may be negative if it began before the data)."""
    end: int
    """Last day index, inclusive."""


def event_windows(
    calendar: pd.DataFrame, first_day: pd.Timestamp, keys: set[str]
) -> list[EventWindow]:
    """Occurrences of the given events as day-index windows relative to `first_day`."""
    windows = []
    for span in event_spans(calendar):
        if span.event in keys:
            start = (pd.Timestamp(span.start) - first_day).days
            end = (pd.Timestamp(span.end) - first_day).days
            windows.append(EventWindow(span.event, start, end))
    return windows


def seasonal_discounts(
    rng: np.random.Generator, n_days: int, n_products: int, windows: list[EventWindow]
) -> np.ndarray:
    """Our event discounts: during each big event a share of products is discounted."""
    depth = np.zeros((n_days, n_products))
    for window in windows:
        share, low, high = defaults.SEASONAL_DISCOUNTS[window.key]
        joins = rng.random(n_products) < share
        cut = np.where(joins, rng.uniform(low, high, n_products), 0.0)
        lo, hi = max(window.start, 0), min(window.end + 1, n_days)
        if lo < hi:
            depth[lo:hi] = np.maximum(depth[lo:hi], cut)
    return depth


# --------------------------------------------------------------------------- our shop


@dataclass(frozen=True)
class OwnPrices:
    cost_shift: np.ndarray
    """k_it: log deviation of the supplier cost from the base cost (the instrument)."""
    cost: np.ndarray
    regular: np.ndarray
    """Regular (list) price, the `original_price` column."""
    price: np.ndarray
    discount: np.ndarray
    """Intended discount depth D_it before rounding."""
    bulk_starts: np.ndarray
    """Days on which an oversized delivery arrives (clearance starts)."""


def own_prices(
    rng: np.random.Generator,
    catalogue: Catalogue,
    n_days: int,
    windows: list[EventWindow],
    shock: np.ndarray,
    *,
    cost_shock_sd: float,
    price_reaction: float,
) -> OwnPrices:
    n = catalogue.n_products
    cost_shift = piecewise_levels(rng, n_days, n, defaults.COST_CHANGE_RATE, cost_shock_sd)
    cost = np.round(catalogue.base_cost * np.exp(cost_shift), 2)
    seasonal = seasonal_discounts(rng, n_days, n, windows)
    clearance, bulk_starts = random_spells(rng, n_days, n, defaults.CLEARANCE)
    promo, _ = random_spells(rng, n_days, n, defaults.OWN_PROMO)
    discount = np.maximum(np.maximum(seasonal, clearance), promo)
    log_regular = (
        np.log(catalogue.list_price) + defaults.COST_PASS_THROUGH * cost_shift
    ) + price_reaction * shock
    regular = round_price(np.exp(log_regular))
    price = np.minimum(round_price(np.exp(log_regular) * (1.0 - discount)), regular)
    return OwnPrices(cost_shift, cost, regular, price, discount, bulk_starts)


# --------------------------------------------------------------------------- competitors


@dataclass(frozen=True)
class CompetitorPrices:
    """Arrays of shape (competitors, days, products)."""

    names: list[str]
    regular: np.ndarray
    price: np.ndarray
    discount: np.ndarray
    in_stock: np.ndarray
    lead_days: dict[str, int]
    lag_days: dict[str, int]


def competitor_prices(
    rng: np.random.Generator,
    catalogue: Catalogue,
    n_days: int,
    windows: list[EventWindow],
    competitors: list[CompetitorConfig],
) -> CompetitorPrices:
    """Every competitor lists every product, with its own price level, repricing, promotions,
    personality-driven event discounts and out-of-stock spells."""
    n = catalogue.n_products
    k = len(competitors)
    regular = np.zeros((k, n_days, n))
    own_discount = np.zeros((k, n_days, n))
    in_stock = np.zeros((k, n_days, n), dtype=bool)
    lead_days: dict[str, int] = {}
    lag_days: dict[str, int] = {}
    for j, comp in enumerate(competitors):
        level = rng.normal(0.0, defaults.COMPETITOR_PRICE_SD, n)
        reprice = piecewise_levels(
            rng, n_days, n, defaults.COMPETITOR_REPRICE_RATE, defaults.COMPETITOR_REPRICE_SD
        )
        regular[j] = catalogue.list_price * comp.price_index * np.exp(level + reprice)
        own_discount[j], _ = random_spells(rng, n_days, n, defaults.COMPETITOR_PROMO)
        if comp.personality == "leader":
            lead = int(rng.integers(defaults.LEADER_LEAD_DAYS[0], defaults.LEADER_LEAD_DAYS[1] + 1))
            lead_days[comp.name] = lead
            own_discount[j] = np.maximum(
                own_discount[j], _leader_event_discounts(rng, catalogue, n_days, windows, lead)
            )
        in_stock[j] = markov_in_stock(
            rng, n_days, n, comp.stockout_rate, defaults.COMPETITOR_OOS_SPELL_DAYS
        )

    discount = own_discount.copy()
    leaders = [j for j, c in enumerate(competitors) if c.personality == "leader"]
    for j, comp in enumerate(competitors):
        if comp.personality != "follower":
            continue
        sources = leaders or [i for i in range(k) if i != j]
        if not sources:
            continue
        signal = own_discount[sources].max(axis=0)
        lag = int(rng.integers(defaults.FOLLOWER_LAG_DAYS[0], defaults.FOLLOWER_LAG_DAYS[1] + 1))
        lag_days[comp.name] = lag
        match = rng.uniform(*defaults.FOLLOWER_MATCH)
        responsive = rng.random(n) < defaults.FOLLOWER_RESPONSIVE_PROB
        followed = np.zeros((n_days, n))
        followed[lag:] = signal[: n_days - lag] * match * responsive
        discount[j] = np.maximum(own_discount[j], followed)

    rounded_regular = round_price(regular)
    price = np.minimum(round_price(regular * (1.0 - discount)), rounded_regular)
    return CompetitorPrices(
        names=[c.name for c in competitors],
        regular=rounded_regular,
        price=price,
        discount=discount,
        in_stock=in_stock,
        lead_days=lead_days,
        lag_days=lag_days,
    )


def _leader_event_discounts(
    rng: np.random.Generator,
    catalogue: Catalogue,
    n_days: int,
    windows: list[EventWindow],
    lead: int,
) -> np.ndarray:
    """A leader decides per event and category whether to run a promotion, then discounts a
    share of that category's products from `lead` days before the event until it ends."""
    n = catalogue.n_products
    depth = np.zeros((n_days, n))
    n_categories = len(catalogue.categories)
    for window in windows:
        prob = defaults.LEADER_CATEGORY_PROB.get(window.key, defaults.LEADER_MINOR_EVENT_PROB)
        runs = (rng.random(n_categories) < prob)[catalogue.category_index]
        joins = runs & (rng.random(n) < defaults.LEADER_PRODUCT_PROB)
        cut = np.where(joins, rng.uniform(*defaults.LEADER_DEPTH, n), 0.0)
        lo, hi = max(window.start - lead, 0), min(window.end + 1, n_days)
        if lo < hi:
            depth[lo:hi] = np.maximum(depth[lo:hi], cut)
    return depth


def cheapest_in_stock(prices: CompetitorPrices) -> tuple[np.ndarray, np.ndarray]:
    """q_it and the out-of-stock share, with the shared rule of `models.demand`: the cheapest
    price among competitors in stock; if none is in stock, the cheapest listed price (share 1)."""
    in_stock_price = np.where(prices.in_stock, prices.price, np.inf).min(axis=0)
    listed = prices.price.min(axis=0)
    q = np.where(np.isfinite(in_stock_price), in_stock_price, listed)
    share = 1.0 - prices.in_stock.mean(axis=0)
    return q, share
