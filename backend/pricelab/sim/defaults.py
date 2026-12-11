"""Fixed behavioural constants of the simulated market (the knobs not exposed in the config).

Everything here is part of the ground truth: the true values that the models should recover are
recorded in `SimulationTruth` (event lifts, day-of-week effects) or in `truth.extra`.
"""

from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------- demand

EVENT_LIFTS: dict[str, float] = {
    # Retail events: big lifts, with a build-up before them (features.BUILD_UP_DAYS).
    "black_friday": 0.70,
    "pre_new_year": 0.45,
    "back_to_school": 0.15,
    "valentines_day": 0.12,
    # Public holidays: shops are quiet on some, gift days help a little on others.
    "new_year": -0.20,
    "orthodox_christmas": -0.15,
    "easter": -0.10,
    "unity_day": -0.05,
    "mariamoba": -0.05,
    "epiphany": 0.0,
    "victory_day": 0.0,
    "st_andrews_day": 0.0,
    "svetitskhovloba": 0.03,
    "independence_day": 0.05,
    "giorgoba": 0.05,
    "mothers_day": 0.08,
    "womens_day": 0.12,
}
"""Log-scale lift h_e of each event at holiday_strength = 1 (the config multiplies them)."""

DAY_OF_WEEK: tuple[float, ...] = (-0.06, -0.08, -0.05, -0.02, 0.04, 0.12, 0.05)
"""Log effects Monday..Sunday; they sum to zero."""

OWN_LOW_STOCK_EFFECT = 0.0
"""True effect of the low-own-stock flag: none. Low stock only *hides* demand (censoring)."""

BASE_DEMAND_AT_100 = 6.0
"""Expected units per day of a product listed at 100 GEL (before noise)."""
BASE_DEMAND_PRICE_SLOPE = -0.8
"""Cheap items sell more: log base demand falls by 0.8 per unit of log list price."""
BASE_DEMAND_SD = 0.35
BASE_DEMAND_RANGE = (0.15, 25.0)

SEASON_AMPLITUDE = (0.05, 0.20)
"""Amplitude range of each category's yearly cycle (log scale), drawn per category."""
SUMMER_CATEGORY_AMPLITUDE = 0.40
SUMMER_PEAK_DAY_OF_YEAR = 196  # mid-July: air conditioners
SUMMER_KEYWORDS = ("air", "condition", "cool", "fan")

# --------------------------------------------------------------------------- our pricing

UNIT_COST_SHARE = (0.60, 0.80)
"""Unit cost as a share of the list price (uniform per product)."""
COST_CHANGE_RATE = 1.0 / 60.0
"""Daily probability that a product's supplier cost moves to a new level."""
COST_PASS_THROUGH = 0.8
"""Elasticity of our regular price to the supplier cost: the instrument's first stage."""
PRICE_REACTION = 0.10
"""d log(price) / d u at price_endogeneity = 1: a demand shock that raises demand by 10% raises
our regular price by about 1%. This is the endogeneity that only M4 corrects."""


@dataclass(frozen=True)
class SpellSpec:
    """Random spells (promotions, clearance): start rate per day, length and depth ranges."""

    rate: float
    min_days: int
    max_days: int
    depth_low: float
    depth_high: float


OWN_PROMO = SpellSpec(rate=1 / 40, min_days=3, max_days=7, depth_low=0.10, depth_high=0.25)
"""Short promotions, about one every 40 days per product."""
CLEARANCE = SpellSpec(rate=1 / 365, min_days=10, max_days=21, depth_low=0.10, depth_high=0.25)
"""Clearance follows an oversized delivery (a supplier bulk deal, about once a year per product):
the shop discounts for two to three weeks to move the extra stock. The deal arrives at random,
independent of sales, so the discount does not leak the demand shock into the price. (Clearance
days have full shelves, so they are rarely sold out; promotions and events, by contrast, raise
demand and cause stockouts.)"""
BULK_DAYS_OF_DEMAND = (15.0, 30.0)
"""An oversized delivery holds this many days of base demand."""

SEASONAL_DISCOUNTS: dict[str, tuple[float, float, float]] = {
    "black_friday": (0.75, 0.10, 0.30),
    "pre_new_year": (0.65, 0.08, 0.25),
    "valentines_day": (0.25, 0.05, 0.15),
    "back_to_school": (0.30, 0.05, 0.15),
}
"""Per event: (share of products discounted, lowest depth, highest depth). Every shop discounts
during the big events, exactly when demand is high anyway: the omitted-variable trap for M0."""

# --------------------------------------------------------------------------- competitors

COMPETITOR_PROMO = SpellSpec(rate=1 / 60, min_days=3, max_days=7, depth_low=0.05, depth_high=0.20)
COMPETITOR_PRICE_SD = 0.04
"""Product-level deviation of a competitor's price from its price index (log sd)."""
COMPETITOR_REPRICE_RATE = 1.0 / 90.0
COMPETITOR_REPRICE_SD = 0.03
COMPETITOR_OOS_SPELL_DAYS = 4.0
"""Mean length of a competitor's out-of-stock spell (days)."""

LEADER_LEAD_DAYS = (4, 10)
"""Leaders start event discounts this many days before the event (drawn per leader)."""
LEADER_CATEGORY_PROB = {"black_friday": 0.9, "pre_new_year": 0.9}
LEADER_MINOR_EVENT_PROB = 0.4
LEADER_PRODUCT_PROB = 0.7
LEADER_DEPTH = (0.10, 0.30)

FOLLOWER_LAG_DAYS = (2, 5)
"""Followers copy the leaders' discounts after this many days (drawn per follower)."""
FOLLOWER_MATCH = (0.7, 1.0)
"""Share of the leaders' discount depth a follower matches (drawn per follower)."""
FOLLOWER_RESPONSIVE_PROB = 0.8
"""Share of products on which a follower reacts at all."""

# --------------------------------------------------------------------------- stock

LEAD_TIME_DAYS = (3, 9)
"""Supplier lead time, uniform on these whole days (inclusive)."""


@dataclass(frozen=True)
class StockPolicy:
    """(s, S) policy in days of base demand: reorder at s = cover * mean lead-time demand."""

    reorder_cover: float
    cycle_days: float


STOCK_POLICIES: dict[str, StockPolicy] = {
    "none": StockPolicy(reorder_cover=6.0, cycle_days=40.0),
    "low": StockPolicy(reorder_cover=1.6, cycle_days=21.0),
    "medium": StockPolicy(reorder_cover=1.0, cycle_days=18.0),
    "high": StockPolicy(reorder_cover=0.3, cycle_days=14.0),
}
"""Calibrated so that stockouts hit about 0 / 2-4% / 5-10% / 15-25% of product-days."""

CALENDAR_LOOKAHEAD_DAYS = 31
"""The simulator's calendar runs this far past the last day so that build-ups before an event
just after the data end are still simulated (shoppers do not know where the data stops)."""
