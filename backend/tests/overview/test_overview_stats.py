"""Overview statistics on a hand-made dataset (every number checked by hand) and speed."""

from __future__ import annotations

import dataclasses
import math
import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pricelab import overview
from pricelab.errors import NotFound
from pricelab.optimize.context import product_facts, product_histories
from pricelab.overview import cache
from pricelab.schema import AnalysisState, SimulationConfig
from pricelab.sim import simulate_market
from tests.overview.builders import bare_dataset, hand_dataset, large_dataset


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    cache.clear()


def test_kpis_by_hand() -> None:
    ds = hand_dataset()
    kpis = overview.dataset_overview(ds, overview.dataset_summary(ds, [])).kpis
    assert kpis.total_units == 13
    assert kpis.total_revenue == 860  # P1: 200 + 0 + 300 + 0; P2: 50 + 50 + 160 + 100
    assert kpis.discount_frequency == pytest.approx(2 / 8)  # P1 day 2, P2 day 3
    assert kpis.mean_discount_depth == pytest.approx((0.1 + 0.2) / 2)
    assert kpis.stockout_rate == pytest.approx(2 / 8)  # P1 day 4 (0 >= 0), P2 day 3 (4 >= 4)
    assert kpis.competitor_out_of_stock_rate == pytest.approx(2 / 8)
    # Cheapest in-stock competitor price for P1 is 95 every day (Rival B is cheaper on days 2
    # and 3, but out of stock then). P2 has no competitor rows and is left out.
    expected_gap = (3 * math.log(100 / 95) + math.log(90 / 95)) / 4
    assert kpis.mean_gap_to_cheapest_competitor == pytest.approx(expected_gap)


def test_category_stats_by_hand() -> None:
    ds = hand_dataset()
    stats = overview.dataset_overview(ds, overview.dataset_summary(ds, [])).by_category
    assert [c.category for c in stats] == ["TVs", "Phones"]  # products-table order
    tvs, phones = stats
    assert tvs.n_products == 1
    assert tvs.mean_price == pytest.approx(97.5)
    assert tvs.mean_units_per_period == pytest.approx(1.25)
    assert tvs.discount_frequency == pytest.approx(0.25)
    assert tvs.mean_discount_depth == pytest.approx(0.1)
    assert tvs.stockout_rate == pytest.approx(0.25)
    assert phones.mean_price == pytest.approx(47.5)
    assert phones.mean_discount_depth == pytest.approx(0.2)


def test_overview_events_and_quality() -> None:
    ds = hand_dataset()
    result = overview.dataset_overview(ds, overview.dataset_summary(ds, []))
    assert [(e.event, e.start, e.end) for e in result.events] == [
        ("new_year", date(2025, 1, 1), date(2025, 1, 2))  # 8 March is outside the data
    ]
    assert result.events[0].label == "New Year"
    assert result.quality.ok
    assert [i.code for i in result.quality.issues] == ["too_little_data"]  # 4 days < 30
    assert result.quality.degraded == []
    assert result.quality.n_rows == {
        "own_sales": 8,
        "competitor_prices": 8,
        "products": 2,
        "calendar": 3,
    }
    result.model_dump_json()  # no NaN or infinity anywhere


def test_overview_keeps_the_latest_summary() -> None:
    ds = hand_dataset()
    first = overview.dataset_overview(ds, overview.dataset_summary(ds, []))
    ready = AnalysisState(kind="drivers", status="ready")
    second = overview.dataset_overview(ds, overview.dataset_summary(ds, [ready]))
    assert first.dataset.analyses == []
    assert second.dataset.analyses == [ready]
    assert second.kpis == first.kpis


def test_list_products() -> None:
    p1, p2 = overview.list_products(hand_dataset())
    assert p1.product_id == "P1"
    assert p1.name == "TV one"
    assert p1.category == "TVs"
    assert p1.brand == "Norvik"
    assert p1.unit_cost == 80  # own_sales.cost wins over the products table's 75
    assert p1.n_periods == 4
    assert p1.mean_price == pytest.approx(97.5)
    assert p1.mean_units == pytest.approx(1.25)
    assert p1.discount_frequency == pytest.approx(0.25)
    assert p1.stockout_rate == pytest.approx(0.25)
    assert p2.unit_cost == 30  # no table cost: the latest own_sales.cost


def test_unit_cost_is_the_latest_known_cost() -> None:
    """The cost what-if and best price use: the latest known cost, the table only as fallback."""
    ds = hand_dataset()
    sales = ds.own_sales.copy()
    # P1's supplier cost rises, and its last day has no cost: the latest known one is 90.
    # P2 has no cost in own_sales at all: the products table's 60 is the fallback.
    sales["cost"] = [80.0, 80.0, 90.0, np.nan] + [np.nan] * 4
    products = ds.products.assign(unit_cost=[np.nan, 60.0])
    ds = dataclasses.replace(ds, own_sales=sales.iloc[::-1], products=products)  # any row order
    p1, p2 = overview.list_products(ds)
    assert p1.unit_cost == 90  # not the mean (83.33) and not the first (80)
    assert p2.unit_cost == 60


def test_unit_cost_matches_what_if_and_best_price() -> None:
    """On a simulated market (costs move every day), each product has one cost everywhere."""
    ds = simulate_market(SimulationConfig(n_products=12, n_days=150, seed=5), dataset_id="c")
    facts = product_facts(ds, product_histories(ds))
    shown = {p.product_id: p.unit_cost for p in overview.list_products(ds)}
    means = ds.own_sales.groupby(ds.own_sales["product_id"].astype("str"))["cost"].mean()
    assert shown.keys() == facts.keys()
    for product_id, info in facts.items():
        assert shown[product_id] == pytest.approx(info.unit_cost)
    assert any(abs(shown[p] - means[p]) > 0.01 for p in shown)  # the mean would differ


def test_products_without_stock_or_names() -> None:
    p1, _ = overview.list_products(bare_dataset())
    assert p1.name == "P1"
    assert p1.category == "all"
    assert p1.brand is None
    assert p1.unit_cost is None
    assert p1.stockout_rate is None


def test_product_series() -> None:
    series = overview.product_series(hand_dataset(), "P1")
    assert series.product.product_id == "P1"
    assert [p.date for p in series.points] == [date(2025, 1, d) for d in range(1, 5)]
    assert [p.discount_depth for p in series.points] == pytest.approx([0, 0.1, 0, 0])
    assert [p.is_stockout for p in series.points] == [False, False, False, True]
    assert [p.stock_on_hand for p in series.points] == [5, 3, 4, 0]
    assert [p.true_demand for p in series.points] == [2, 0, 3, 2]  # demand 2 > sales 0 on day 4
    assert [c.competitor for c in series.competitors] == ["Rival A", "Rival B"]
    rival_b = series.competitors[1]
    assert [p.in_stock for p in rival_b.points] == [True, False, False, True]
    assert [p.price for p in rival_b.points] == [98, 80, 80, 98]
    assert [e.event for e in series.events] == ["new_year"]
    series.model_dump_json()


def test_product_series_without_optional_data() -> None:
    series = overview.product_series(bare_dataset(), "P2")
    assert series.competitors == []
    assert series.events == []
    assert all(p.stock_on_hand is None and p.true_demand is None for p in series.points)
    assert not any(p.is_stockout for p in series.points)


def test_unknown_product() -> None:
    with pytest.raises(NotFound, match="P9"):
        overview.product_series(hand_dataset(), "P9")


def test_dataset_summary() -> None:
    ds = hand_dataset()
    states = [AnalysisState(kind="drivers", status="not_run")]
    summary = overview.dataset_summary(ds, states)
    assert summary.start_date == date(2025, 1, 1)
    assert summary.end_date == date(2025, 1, 4)
    assert summary.n_periods == 4
    assert summary.n_products == 2
    assert summary.n_rows == 8
    assert summary.categories == ["TVs", "Phones"]
    assert summary.competitors == ["Rival A", "Rival B"]
    assert summary.analyses == states
    assert summary.capabilities.has_truth is False  # the hand-made dataset has no truth object
    codes = [n.code for n in summary.notices]
    assert codes == ["simulated_data", "dataset_note"]
    assert summary.notices[1].message == "A note about the data."


def test_summary_notices_in_degraded_mode() -> None:
    summary = overview.dataset_summary(bare_dataset(), [])
    assert [n.code for n in summary.notices] == [
        "no_competitor_data",
        "no_stock_data",
        "no_cost_data",
    ]
    assert all(n.level == "warning" for n in summary.notices)
    assert summary.categories == ["all"]
    assert summary.competitors == []


def test_quality_report_of_an_existing_dataset() -> None:
    ds = bare_dataset()
    ds.own_sales = ds.own_sales[ds.own_sales["date"] != pd.Timestamp("2025-01-03")]
    report = overview.quality_report(ds)
    assert report.frequency == "daily"
    assert "date_gaps" in [i.code for i in report.issues]
    assert any("No competitor data" in d for d in report.degraded)
    assert any("category 'all'" in d for d in report.degraded)
    assert report.capabilities.has_events is False


def test_results_are_reused_for_the_same_dataset_only() -> None:
    ds = hand_dataset()
    first = overview.quality_report(ds)
    assert overview.quality_report(ds) is first
    ds.own_sales = ds.own_sales[ds.own_sales["date"] != pd.Timestamp("2025-01-03")]
    assert overview.quality_report(ds) is not first  # a new sales table is a new dataset


def test_speed_on_a_simulator_sized_dataset() -> None:
    ds = large_dataset()  # 146,000 sales rows, 584,000 competitor rows
    timings = {}
    for name, call in {
        "summary": lambda: overview.dataset_summary(ds, []),
        "overview": lambda: overview.dataset_overview(ds, overview.dataset_summary(ds, [])),
        "overview again": lambda: overview.dataset_overview(ds, overview.dataset_summary(ds, [])),
        "products": lambda: overview.list_products(ds),
        "series": lambda: overview.product_series(ds, "P123"),
    }.items():
        start = time.perf_counter()
        call()
        timings[name] = time.perf_counter() - start
    # Generous bounds (a slow CI machine); typical values are 0.02, 0.45, 0.02, 0.05, 0.07 s.
    assert timings["summary"] < 0.5, timings
    assert timings["overview"] < 3.0, timings
    assert timings["overview again"] < 0.2, timings
    assert timings["products"] < 1.0, timings
    assert timings["series"] < 0.5, timings
    result = overview.dataset_overview(ds, overview.dataset_summary(ds, []))
    assert result.quality.issues == []
    assert len(overview.product_series(ds, "P123").points) == 730
