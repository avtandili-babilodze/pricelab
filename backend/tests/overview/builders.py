"""Datasets for the overview tests: a tiny hand-made one and a large synthetic one."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from pricelab.schema import Dataset

DAYS = pd.date_range("2025-01-01", periods=4)


def _str(values: list[str]) -> pd.Series:
    return pd.Series(values, dtype="str")


def hand_dataset() -> Dataset:
    """Two products over four days; every statistic can be checked by hand.

    P1 (TVs):    units 2 0 3 0, price 100 90 100 100 (list 100), stock 5 3 4 0
    P2 (Phones): units 1 1 4 2, price  50 50  40  50 (list  50), stock 9 8 4 3
    Stockouts (units >= opening stock): P1 on day 4 (0 >= 0), P2 on day 3 (4 >= 4).
    Competitors for P1 only: Rival A at 95 always in stock; Rival B at 98, 80, 80, 98, out of
    stock on days 2 and 3.
    """
    sales = pd.DataFrame(
        {
            "date": list(DAYS) * 2,
            "product_id": _str(["P1"] * 4 + ["P2"] * 4),
            "units_sold": [2.0, 0.0, 3.0, 0.0, 1.0, 1.0, 4.0, 2.0],
            "price": [100.0, 90.0, 100.0, 100.0, 50.0, 50.0, 40.0, 50.0],
            "original_price": [100.0] * 4 + [50.0] * 4,
            "stock_on_hand": [5.0, 3.0, 4.0, 0.0, 9.0, 8.0, 4.0, 3.0],
            "cost": [80.0] * 4 + [30.0] * 4,
        }
    )
    products = pd.DataFrame(
        {
            "product_id": _str(["P1", "P2"]),
            "category": _str(["TVs", "Phones"]),
            "brand": _str(["Norvik", "Altair"]),
            "name": _str(["TV one", "Phone two"]),
            "unit_cost": [75.0, np.nan],
        }
    )
    competitors = pd.DataFrame(
        {
            "date": list(DAYS) * 2,
            "competitor": _str(["Rival B"] * 4 + ["Rival A"] * 4),
            "product_id": _str(["P1"] * 8),
            "price": [98.0, 80.0, 80.0, 98.0, 95.0, 95.0, 95.0, 95.0],
            "original_price": [98.0] * 4 + [95.0] * 4,
            "in_stock": [True, False, False, True, True, True, True, True],
        }
    )
    calendar = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-03-08"]),
            "event": _str(["new_year", "new_year", "womens_day"]),
            "kind": _str(["holiday", "holiday", "holiday"]),
        }
    )
    true_demand = pd.DataFrame(
        {
            "date": list(DAYS) * 2,
            "product_id": _str(["P1"] * 4 + ["P2"] * 4),
            "expected_demand": [2.0, 1.0, 2.5, 2.0, 1.5, 1.5, 3.0, 2.0],
            "demand": [2.0, 0.0, 3.0, 2.0, 1.0, 1.0, 5.0, 2.0],
        }
    )
    return Dataset(
        id="hand1",
        name="hand-made",
        source="simulated",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        own_sales=sales,
        products=products,
        calendar=calendar,
        competitor_prices=competitors,
        true_demand=true_demand,
        notes=["A note about the data."],
    )


def bare_dataset() -> Dataset:
    """Sales only (no competitors, stock or cost): the degraded case."""
    full = hand_dataset()
    sales = full.own_sales.drop(columns=["stock_on_hand", "cost"])
    products = pd.DataFrame({"product_id": _str(["P1", "P2"]), "category": _str(["all", "all"])})
    return Dataset(
        id="bare1",
        name="bare",
        source="upload",
        created_at=full.created_at,
        own_sales=sales,
        products=products,
        calendar=full.calendar.iloc[:0],
    )


def large_dataset(
    n_products: int = 200, n_days: int = 730, n_competitors: int = 4, seed: int = 7
) -> Dataset:
    """A simulator-sized dataset (146,000 sales rows, 584,000 competitor rows) for speed tests."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days)
    ids = np.array([f"P{i:03d}" for i in range(n_products)])
    list_price = rng.uniform(50, 2000, n_products)
    product = np.repeat(ids, n_days)
    date = np.tile(days.to_numpy(), n_products)
    original = np.round(np.repeat(list_price, n_days), 2)
    discount = np.where(rng.random(n_products * n_days) < 0.2, rng.uniform(0.05, 0.3), 0.0)
    price = np.round(original * (1 - discount), 2)
    stock = rng.integers(0, 30, n_products * n_days).astype(float)
    units = np.minimum(rng.poisson(2.0, n_products * n_days), stock)
    sales = pd.DataFrame(
        {
            "date": date,
            "product_id": pd.Series(product, dtype="str"),
            "units_sold": units,
            "price": price,
            "original_price": original,
            "stock_on_hand": stock,
            "stockout": units >= stock,
        }
    ).sort_values(["date", "product_id"], ignore_index=True)
    names = [f"Rival {chr(65 + k)}" for k in range(n_competitors)]
    comp = pd.DataFrame(
        {
            "date": np.tile(date, n_competitors),
            "competitor": pd.Series(np.repeat(names, len(date)), dtype="str"),
            "product_id": pd.Series(np.tile(product, n_competitors), dtype="str"),
            "price": np.tile(original, n_competitors) * rng.uniform(0.85, 1.1, len(date) * 4),
            "original_price": np.tile(original, n_competitors) * 1.1,
            "in_stock": rng.random(len(date) * n_competitors) > 0.08,
        }
    )
    products = pd.DataFrame(
        {
            "product_id": pd.Series(ids, dtype="str"),
            "category": pd.Series(np.array(["TVs", "Phones", "Fridges"])[np.arange(200) % 3]),
            "name": pd.Series([f"Product {i}" for i in range(n_products)], dtype="str"),
            "unit_cost": list_price * 0.7,
        }
    )
    calendar = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2025-01-01"]),
            "event": pd.Series(["new_year"] * 3, dtype="str"),
            "kind": pd.Series(["holiday"] * 3, dtype="str"),
        }
    )
    return Dataset(
        id="big1",
        name="big",
        source="simulated",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        own_sales=sales,
        products=products,
        calendar=calendar,
        competitor_prices=comp,
    )
