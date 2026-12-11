"""Does the simulated market look like a real electronics retailer? (PLAN phase 1 'done when')."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricelab.retail_calendar import black_friday
from pricelab.schema import Dataset
from tests.sim.sim_helpers import simulate

STOCKOUT_TARGETS = {"low": (0.02, 0.04), "medium": (0.05, 0.10), "high": (0.15, 0.25)}


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_stockout_rate_matches_the_level(level: str) -> None:
    sales = simulate(stockout_level=level, n_products=80, n_days=365, seed=21).own_sales
    low, high = STOCKOUT_TARGETS[level]
    assert low <= sales["stockout"].mean() <= high


def test_no_stockouts_means_stock_never_binds() -> None:
    dataset = simulate(stockout_level="none", n_products=60, n_days=365, seed=21)
    sales = dataset.own_sales
    assert not sales["stockout"].any()
    assert (sales["units_sold"] < sales["stock_on_hand"]).all()
    np.testing.assert_array_equal(sales["units_sold"], dataset.true_demand["demand"])


def test_discounts_are_frequent_but_not_constant(market: Dataset) -> None:
    sales = market.own_sales
    depth = 1.0 - sales["price"] / sales["original_price"]
    discounted = depth > 0.02
    assert 0.10 <= discounted.mean() <= 0.35
    assert 0.08 <= depth[discounted].mean() <= 0.25


def test_shops_discount_more_during_big_events(market: Dataset) -> None:
    sales = market.own_sales.merge(market.calendar[["date", "event"]], on="date", how="left")
    depth = 1.0 - sales["price"] / sales["original_price"]
    in_bf = sales["event"] == "black_friday"
    assert (depth[in_bf] > 0.02).mean() > 2.0 * (depth[sales["event"].isna()] > 0.02).mean()


def test_holiday_lift_is_visible_in_sales(market: Dataset) -> None:
    """Black Friday week sells far more than the month before it, and New Year's Day less."""
    sales = market.own_sales.groupby("date")["units_sold"].sum()
    friday = pd.Timestamp(black_friday(2024))
    bf_week = sales[friday - pd.Timedelta(days=3) : friday + pd.Timedelta(days=3)].mean()
    month_before = sales[friday - pd.Timedelta(days=40) : friday - pd.Timedelta(days=12)].mean()
    assert bf_week > 1.6 * month_before
    expected = market.true_demand.groupby("date")["expected_demand"].sum()
    new_year = expected[pd.Timestamp("2025-01-01")]
    early_january = expected[pd.Timestamp("2025-01-09") : pd.Timestamp("2025-01-18")].mean()
    assert new_year < early_january


def test_cheap_products_sell_more(market: Dataset) -> None:
    per_product = market.own_sales.groupby("product_id").agg(
        units=("units_sold", "mean"), price=("original_price", "median")
    )
    assert per_product["units"].between(0.05, 40).all()
    assert (
        np.corrcoef(np.log(per_product["price"]), np.log(per_product["units"] + 0.01))[0, 1] < -0.4
    )


def test_costs_are_a_share_of_the_list_price_and_move(market: Dataset) -> None:
    products = market.products.set_index("product_id")
    sales = market.own_sales
    share = products["unit_cost"] / sales.groupby("product_id")["original_price"].median()
    assert share.between(0.5, 0.9).all()
    moves = sales.groupby("product_id")["cost"].nunique()
    assert (moves > 1).mean() > 0.9


def test_no_cost_shocks_means_constant_cost() -> None:
    sales = simulate(cost_shock_sd=0.0, n_products=12, n_days=150).own_sales
    assert (sales.groupby("product_id")["cost"].nunique() == 1).all()


def _competitor_depth(dataset: Dataset) -> pd.DataFrame:
    comp = dataset.competitor_prices
    depth = 1.0 - comp["price"] / comp["original_price"]
    return comp.assign(depth=depth).pivot_table(
        index=["date", "product_id"], columns="competitor", values="depth"
    )


def test_leaders_discount_ahead_of_black_friday(market: Dataset) -> None:
    depth = _competitor_depth(market)
    dates = depth.index.get_level_values("date")
    start = pd.Timestamp(black_friday(2024)) - pd.Timedelta(days=3)
    ahead = (dates >= start - pd.Timedelta(days=4)) & (dates < start)
    quiet = (dates >= start - pd.Timedelta(days=60)) & (dates < start - pd.Timedelta(days=20))
    for name, personality in market.truth.competitor_personalities.items():
        rate_ahead = (depth.loc[ahead, name] > 0.05).mean()
        rate_quiet = (depth.loc[quiet, name] > 0.05).mean()
        if personality == "leader":
            assert rate_ahead > 3.0 * rate_quiet, name


def test_followers_copy_leaders_with_a_lag(market: Dataset) -> None:
    """A follower's discount correlates best with the leaders' discount a few days earlier."""
    depth = _competitor_depth(market)
    leaders = [n for n, p in market.truth.competitor_personalities.items() if p == "leader"]
    followers = [n for n, p in market.truth.competitor_personalities.items() if p == "follower"]
    by_product = depth.reset_index().sort_values(["product_id", "date"])
    leader_max = by_product[leaders].max(axis=1)
    for follower in followers:
        correlations = []
        for lag in range(9):
            shifted = leader_max.groupby(by_product["product_id"]).shift(lag)
            ok = shifted.notna()
            correlations.append(np.corrcoef(by_product.loc[ok, follower], shifted[ok])[0, 1])
        best = int(np.argmax(correlations))
        assert 2 <= best <= 5, (follower, np.round(correlations, 2))
        assert correlations[best] > 0.3


def test_competitor_stockouts_come_in_spells(market: Dataset) -> None:
    comp = market.competitor_prices.sort_values(["competitor", "product_id", "date"])
    for config in market.truth.config.competitors:
        rows = comp[comp["competitor"] == config.name]
        out = ~rows["in_stock"].to_numpy()
        assert out.mean() == pytest.approx(config.stockout_rate, abs=0.03)
        starts = np.sum(out[1:] & ~out[:-1])
        assert out.sum() / max(starts, 1) > 2.5  # mean spell length in days
