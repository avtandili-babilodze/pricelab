"""The simulator: determinism, schema conformity, truth completeness, the demand equation."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from pricelab.models.demand import competitor_summary
from pricelab.schema import Dataset, SimulationConfig, SimulationTruth
from pricelab.sim import simulate_market
from tests.sim.sim_helpers import demand_shock, simulate


def test_same_config_gives_identical_market(market: Dataset) -> None:
    again = simulate()
    pd.testing.assert_frame_equal(market.own_sales, again.own_sales)
    pd.testing.assert_frame_equal(market.competitor_prices, again.competitor_prices)
    pd.testing.assert_frame_equal(market.products, again.products)
    pd.testing.assert_frame_equal(market.true_demand, again.true_demand)
    assert market.truth == again.truth


def test_another_seed_gives_another_market(market: Dataset) -> None:
    other = simulate(seed=4)
    assert not market.own_sales["units_sold"].equals(other.own_sales["units_sold"])


def test_tables_follow_the_schema(market: Dataset) -> None:
    market.check()
    assert market.source == "simulated"
    assert market.frequency == "daily"
    sales = market.own_sales
    assert len(sales) == 40 * 400
    assert not sales.isna().any().any()
    assert sales["product_id"].dtype == "str"
    assert sales["stockout"].dtype == bool
    assert (sales["price"] > 0).all()
    assert (sales["price"] <= sales["original_price"]).all()
    assert not sales.duplicated(["date", "product_id"]).any()
    comp = market.competitor_prices
    assert comp is not None
    assert not comp.duplicated(["date", "competitor", "product_id"]).any()
    assert (comp["price"] <= comp["original_price"]).all()
    assert set(market.products.columns) >= {"product_id", "category", "brand", "name", "unit_cost"}
    assert market.calendar["date"].between(sales["date"].min(), sales["date"].max()).all()


def test_sales_are_demand_capped_by_stock(market: Dataset) -> None:
    sales = market.own_sales
    demand = market.true_demand
    assert (
        demand[["date", "product_id"]].to_numpy() == sales[["date", "product_id"]].to_numpy()
    ).all()
    expected_sales = np.minimum(demand["demand"], sales["stock_on_hand"])
    np.testing.assert_array_equal(sales["units_sold"], expected_sales)
    np.testing.assert_array_equal(sales["stockout"], sales["units_sold"] >= sales["stock_on_hand"])


def test_truth_lists_every_parameter(market: Dataset) -> None:
    truth = market.truth
    assert isinstance(truth, SimulationTruth)
    categories = [c.name for c in truth.config.categories]
    assert list(truth.elasticity) == categories
    assert list(truth.cross_elasticity) == categories
    assert set(market.calendar["event"]) <= set(truth.event_lifts)
    assert truth.event_lifts["black_friday"] > 0.5
    assert truth.event_lifts["new_year"] < 0
    assert sum(truth.day_of_week) == pytest.approx(0.0, abs=1e-12)
    assert truth.competitor_personalities == {
        c.name: c.personality for c in truth.config.competitors
    }
    assert truth.extra["own_low_stock"] == 0.0
    assert all(f"season:{c}:sin1" in truth.extra for c in categories)


def test_no_competitors_means_no_competitor_table() -> None:
    dataset = simulate(competitors=[], n_products=12, n_days=150)
    dataset.check()
    assert dataset.competitor_prices is None
    assert dataset.truth.cross_elasticity == {}


def test_cheapest_competitor_follows_the_shared_definition(market: Dataset) -> None:
    """The published competitor table and models.demand.competitor_summary give the q and the
    out-of-stock share the simulator used: verified through the demand equation below and
    directly on the rule here."""
    summary = competitor_summary(market.competitor_prices)
    comp = market.competitor_prices
    in_stock_min = comp[comp["in_stock"]].groupby(["date", "product_id"])["price"].min()
    merged = summary.set_index(["date", "product_id"]).join(in_stock_min.rename("in_stock_min"))
    has = merged["in_stock_min"].notna()
    np.testing.assert_allclose(merged.loc[has, "competitor_price"], merged.loc[has, "in_stock_min"])
    assert (merged.loc[~has, "competitor_out_of_stock_share"] == 1.0).all()


def test_demand_equation_is_exactly_the_shared_features(exogenous_market: Dataset) -> None:
    """Removing every known term from log λ leaves an AR(1) shock with the configured φ and σ.

    This only works if the features module (events with build-up, seasonality, competitor
    price rule, reference prices) represents the simulated demand exactly.
    """
    frame = demand_shock(exogenous_market)
    truth = exogenous_market.truth
    current = frame["shock"].to_numpy()
    previous = frame.groupby("product_id")["shock"].shift(1).to_numpy()
    ok = np.isfinite(previous)
    phi = np.sum(current[ok] * previous[ok]) / np.sum(previous[ok] ** 2)
    sigma = np.std(current[ok] - phi * previous[ok])
    # Demeaning a 400-day AR(1) biases φ̂ down by about (1 + φ) / T = 0.004 (Nickell).
    assert phi == pytest.approx(truth.demand_shock_ar, abs=0.03)
    assert sigma == pytest.approx(truth.demand_shock_sd, abs=0.01)


def test_price_endogeneity_switch(exogenous_market: Dataset, endogenous_market: Dataset) -> None:
    """With price_endogeneity = 0 the price carries no trace of the demand shock."""
    exogenous = demand_shock(exogenous_market)
    endogenous = demand_shock(endogenous_market)
    corr_off = np.corrcoef(exogenous["log_price_within"], exogenous["shock"])[0, 1]
    corr_on = np.corrcoef(endogenous["log_price_within"], endogenous["shock"])[0, 1]
    assert abs(corr_off) < 0.02
    assert corr_on > 0.15
    # The instrument is exogenous either way.
    assert abs(np.corrcoef(endogenous["log_cost_within"], endogenous["shock"])[0, 1]) < 0.03


def test_default_market_is_fast() -> None:
    start = time.perf_counter()
    dataset = simulate_market(SimulationConfig(), dataset_id="speed")
    seconds = time.perf_counter() - start
    assert len(dataset.own_sales) == 200 * 730
    assert seconds < 10.0, f"simulating 200 x 730 took {seconds:.1f} s"


def test_progress_is_reported() -> None:
    calls: list[tuple[float, str]] = []
    simulate_market(
        SimulationConfig(n_products=12, n_days=150),
        dataset_id="p",
        progress=lambda f, m: calls.append((f, m)),
    )
    fractions = [f for f, _ in calls]
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0
    assert fractions == sorted(fractions)
    assert len(calls) >= 5
