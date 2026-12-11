"""Test helper: a small market whose competitors have known leader/follower behaviour.

Competitors run *campaigns*: for a few days most products of one category are discounted.

- A leader starts a campaign 4-9 days before each retail event (with probability 0.85) and
  keeps it until the day after the event starts.
- A follower copies every leader campaign on a category 3 days later (probability 0.7), for a
  week.
- Everyone also runs rare background campaigns (about one in 25 weeks per category).

During a campaign each product of the category is discounted with probability 0.8 at the
campaign's depth (10-25% for leaders). Outside campaigns prices sit at the list price. The
calendar runs past the end of the data, as a real calendar would.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from pricelab.schema import Dataset

PERSONALITIES: dict[str, str] = {
    "Rival A": "leader",
    "Rival B": "follower",
    "Rival C": "follower",
    "Rival D": "leader",
}
CATEGORIES = ("TVs", "Fridges", "Phones", "Kitchen")
EVENT = "flash_sale"


def _event_starts(rng: np.random.Generator, n_days: int) -> np.ndarray:
    starts, day = [], int(rng.integers(20, 40))
    while day < n_days:
        starts.append(day)
        day += int(rng.integers(30, 50))
    return np.array(starts)


def _campaigns(
    rng: np.random.Generator, n_days: int, events: np.ndarray, personalities: dict[str, str]
) -> np.ndarray:
    """Campaign depth per (competitor, category, day); 0 = no campaign."""
    names = list(personalities)
    depth = np.zeros((len(names), len(CATEGORIES), n_days))

    def run(k: int, c: int, start: int, length: int, level: float) -> None:
        lo, hi = max(start, 0), min(start + length, n_days)
        if lo < hi:
            depth[k, c, lo:hi] = np.maximum(depth[k, c, lo:hi], level)

    leader_starts: list[tuple[int, int]] = []
    for k, name in enumerate(names):
        if personalities[name] != "leader":
            continue
        for c in range(len(CATEGORIES)):
            for event in events:
                if rng.random() < 0.85:
                    lead = int(rng.integers(4, 10))
                    run(k, c, event - lead, lead + 2, rng.uniform(0.10, 0.25))
                    leader_starts.append((c, event - lead))
    for k, name in enumerate(names):
        if personalities[name] != "follower":
            continue
        for c, start in leader_starts:
            if rng.random() < 0.7:
                run(k, c, start + 3, 7, rng.uniform(0.08, 0.20))
    background = rng.random(depth.shape) < 0.006
    for k, c, day in zip(*np.nonzero(background), strict=True):
        run(int(k), int(c), int(day), int(rng.integers(3, 6)), rng.uniform(0.05, 0.15))
    return depth


def make_competitor_market(
    *,
    seed: int = 3,
    n_days: int = 560,
    per_category: int = 6,
    personalities: dict[str, str] | None = None,
    with_list_price: bool = True,
) -> Dataset:
    rng = np.random.default_rng(seed)
    personalities = personalities or PERSONALITIES
    names = list(personalities)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="D")
    events = _event_starts(rng, n_days + 120)
    campaign = _campaigns(rng, n_days, events, personalities)

    products = [f"{cat[:2].lower()}{i}" for cat in CATEGORIES for i in range(per_category)]
    category_of = np.repeat(np.arange(len(CATEGORIES)), per_category)
    list_price = rng.uniform(100.0, 2000.0, len(products))

    k_idx, p_idx, d_idx = (
        a.ravel()
        for a in np.meshgrid(
            np.arange(len(names)), np.arange(len(products)), np.arange(n_days), indexing="ij"
        )
    )
    level = campaign[k_idx, category_of[p_idx], d_idx]
    on_sale = (level > 0) & (rng.random(len(level)) < 0.8)
    noise = rng.normal(0.0, 0.01, len(level))
    depth = np.where(on_sale, np.clip(level + noise, 0.05, 0.6), 0.0)
    listed = list_price[p_idx] * rng.uniform(0.95, 1.05, len(names))[k_idx]
    competitor_prices = pd.DataFrame(
        {
            "date": dates[d_idx],
            "competitor": pd.Series(np.array(names)[k_idx], dtype="str"),
            "product_id": pd.Series(np.array(products)[p_idx], dtype="str"),
            "price": np.round(listed * (1.0 - depth), 2),
            "original_price": np.round(listed, 2),
            "in_stock": rng.random(len(level)) < 0.92,
        }
    )
    if not with_list_price:
        competitor_prices = competitor_prices.drop(columns="original_price")

    p_own, d_own = (
        a.ravel() for a in np.meshgrid(np.arange(len(products)), np.arange(n_days), indexing="ij")
    )
    our_depth = np.where(rng.random(len(p_own)) < 0.1, rng.uniform(0.05, 0.2, len(p_own)), 0.0)
    own_sales = pd.DataFrame(
        {
            "date": dates[d_own],
            "product_id": pd.Series(np.array(products)[p_own], dtype="str"),
            "units_sold": rng.poisson(3.0, len(p_own)).astype(float),
            "price": list_price[p_own] * (1.0 - our_depth),
            "original_price": list_price[p_own],
        }
    )
    event_days = np.concatenate([np.arange(e, e + 4) for e in events])
    calendar = pd.DataFrame(
        {
            "date": pd.Timestamp("2023-01-02") + pd.to_timedelta(event_days, unit="D"),
            "event": pd.Series([EVENT] * len(event_days), dtype="str"),
            "kind": pd.Series(["retail"] * len(event_days), dtype="str"),
        }
    )
    return Dataset(
        id="revtest",
        name="Synthetic competitor market",
        source="upload",
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        own_sales=own_sales,
        products=pd.DataFrame(
            {
                "product_id": pd.Series(products, dtype="str"),
                "category": pd.Series(np.array(CATEGORIES)[category_of], dtype="str"),
            }
        ),
        calendar=calendar,
        competitor_prices=competitor_prices,
    )


def scramble_after(dataset: Dataset, cut: pd.Timestamp, seed: int) -> Dataset:
    """Replace every competitor price, stock flag and own sale after `cut` with noise."""
    rng = np.random.default_rng(seed)
    competitors = dataset.competitor_prices.copy()  # type: ignore[union-attr]
    late = competitors["date"] > cut
    competitors.loc[late, "price"] = competitors.loc[late, "original_price"] * rng.uniform(
        0.5, 1.0, late.sum()
    )
    competitors.loc[late, "in_stock"] = rng.random(late.sum()) < 0.5
    sales = dataset.own_sales.copy()
    late_sales = sales["date"] > cut
    sales.loc[late_sales, "price"] = sales.loc[late_sales, "original_price"] * rng.uniform(
        0.5, 1.0, late_sales.sum()
    )
    sales.loc[late_sales, "units_sold"] = rng.poisson(9.0, late_sales.sum()).astype(float)
    return Dataset(**{**dataset.__dict__, "competitor_prices": competitors, "own_sales": sales})
