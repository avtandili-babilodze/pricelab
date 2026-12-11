"""The simulated product catalogue: categories, list prices, unit costs and base demand."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pricelab.schema import SimulationConfig
from pricelab.sim import defaults

_BRANDS = ("Arcton", "Brisa", "Kivi", "Lumo", "Nordik", "Orvel", "Voltara", "Zenko")
"""Invented brand names (the market is fictional)."""


@dataclass(frozen=True)
class Catalogue:
    """One entry per product, in product order (P0001, P0002, ...)."""

    product_ids: np.ndarray
    category_index: np.ndarray
    """Index into `categories` for each product."""
    categories: list[str]
    list_price: np.ndarray
    """The typical list price p̄_i (retail-rounded): the reference of the price terms."""
    base_cost: np.ndarray
    base_demand: np.ndarray
    """Expected units per day at the list price on an ordinary day: exp(α_i)."""
    brands: np.ndarray
    names: np.ndarray

    @property
    def n_products(self) -> int:
        return len(self.product_ids)


def split_counts(total: int, weights: list[float]) -> np.ndarray:
    """Split `total` products over categories in proportion to `weights` (largest remainder),
    giving every category at least one product."""
    share = np.asarray(weights, dtype=float) / float(np.sum(weights))
    raw = share * total
    counts = np.maximum(np.floor(raw).astype(int), 1)
    while counts.sum() < total:
        counts[int(np.argmax(raw - counts))] += 1
    while counts.sum() > total:
        over = np.where(counts > 1, counts - raw, -np.inf)
        counts[int(np.argmax(over))] -= 1
    return counts


def charm_price(price: np.ndarray) -> np.ndarray:
    """Retail price points: 49.99 below 100, 349 below 1000, 1249 above."""
    price = np.asarray(price, dtype=float)
    small = np.ceil(price) - 0.01
    medium = np.maximum(np.round(price / 10.0) * 10.0 - 1.0, 99.0)
    large = np.round(price / 50.0) * 50.0 - 1.0
    return np.where(price < 100.0, small, np.where(price < 1000.0, medium, large))


def round_price(price: np.ndarray) -> np.ndarray:
    """Shelf-price rounding: whole lari from 100 GEL, 10 tetri below."""
    price = np.asarray(price, dtype=float)
    return np.where(price >= 100.0, np.round(price), np.round(price, 1))


def build_catalogue(config: SimulationConfig, rng: np.random.Generator) -> Catalogue:
    """Draw the products.

    - Category sizes follow the category weights.
    - List prices are log-uniform on [price_low, price_high], then retail-rounded.
    - Unit cost is a uniform 60-80% share of the list price.
    - Base demand: log d_i = log 6 - 0.8 log(p̄_i / 100) + N(0, 0.35²), clipped to
      [0.15, 25] units/day, so a 40 GEL kettle sells about 12 a day and a 2,500 GEL TV about 0.5.
    """
    counts = split_counts(config.n_products, [c.weight for c in config.categories])
    category_index = np.repeat(np.arange(len(counts)), counts)
    low = np.array([c.price_low for c in config.categories])[category_index]
    high = np.array([c.price_high for c in config.categories])[category_index]
    raw_price = np.exp(rng.uniform(np.log(low), np.log(high)))
    list_price = charm_price(raw_price)
    base_cost = np.round(list_price * rng.uniform(*defaults.UNIT_COST_SHARE, len(list_price)), 2)
    log_demand = (
        np.log(defaults.BASE_DEMAND_AT_100)
        + defaults.BASE_DEMAND_PRICE_SLOPE * np.log(list_price / 100.0)
        + rng.normal(0.0, defaults.BASE_DEMAND_SD, len(list_price))
    )
    base_demand = np.clip(np.exp(log_demand), *defaults.BASE_DEMAND_RANGE)
    n = config.n_products
    product_ids = np.array([f"P{i + 1:04d}" for i in range(n)])
    brands = rng.choice(np.array(_BRANDS), size=n)
    names = np.array(
        [
            f"{brand} {config.categories[c].name} {code}"
            for brand, c, code in zip(
                brands, category_index, rng.integers(100, 1000, n), strict=True
            )
        ]
    )
    return Catalogue(
        product_ids=product_ids,
        category_index=category_index,
        categories=[c.name for c in config.categories],
        list_price=list_price,
        base_cost=base_cost,
        base_demand=base_demand,
        brands=brands,
        names=names,
    )
