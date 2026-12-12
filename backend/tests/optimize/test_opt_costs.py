"""One unit cost per product: the product facts, the what-if baseline, best price and the table.

The rule (`optimize.context`): a history row's cost is `own_sales.cost`, else the products
table's `unit_cost`; a product's unit cost is the cost on its latest row that has one, before
the window starts. The Overview page uses the same rule (`overview.stats.unit_costs`).
"""

from __future__ import annotations

import dataclasses
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pricelab.optimize import best_price, best_price_table, what_if
from pricelab.optimize.context import latest_inputs, product_facts, product_histories
from pricelab.schema import BestPriceRequest, BestPriceTableRequest, Dataset, WhatIfRequest
from tests.optimize.opt_stand_in import make_dataset, make_fit, model_for


@pytest.fixture(scope="module")
def costed() -> Dataset:
    """Daily costs that drift, some missing, and the products table as the fallback.

    - P000: the cost rises over time; its last day has none and the products table has none,
      so the latest known own cost counts (the day before).
    - P001: no own cost at all, so the products table's unit cost is used.
    - P003: its last day has no own cost, so that day takes the products table's cost (the
      table fills the days without one), and that is the latest cost.
    - the rest: an own cost on every day, the last one differing from the mean.
    """
    data = make_dataset()
    sales = data.own_sales.copy()
    ref = sales["original_price"]
    day = (sales["date"] - sales["date"].min()).dt.days
    sales["cost"] = (0.5 * ref * (1 + 0.002 * day)).round(2)
    last = sales.groupby("product_id")["date"].transform("max") == sales["date"]
    sales.loc[last & sales["product_id"].isin(["P000", "P003"]), "cost"] = np.nan
    sales.loc[sales["product_id"] == "P001", "cost"] = np.nan
    products = data.products.copy()
    products.loc[products["product_id"] == "P000", "unit_cost"] = np.nan
    return dataclasses.replace(data, own_sales=sales, products=products)


def expected_cost(data: Dataset, pid: str, before: pd.Timestamp | None = None) -> float:
    """The rule written out: each day's own cost, else the table's; then the latest known."""
    sales = data.own_sales.loc[data.own_sales["product_id"] == pid].sort_values("date")
    if before is not None:
        sales = sales.loc[sales["date"] < before]
    table_cost = data.products.set_index("product_id").at[pid, "unit_cost"]
    return float(sales["cost"].fillna(table_cost).dropna().iloc[-1])


def test_product_facts_and_the_baseline_use_the_same_cost(costed: Dataset) -> None:
    history = product_histories(costed)
    facts = product_facts(costed, history)
    latest = latest_inputs(history, history["date"].max() + pd.Timedelta(days=1))
    for pid, info in facts.items():
        assert info.unit_cost == latest.at[pid, "cost"] == expected_cost(costed, pid), pid
    own = costed.own_sales.loc[costed.own_sales["product_id"] == "P000", "cost"]
    assert facts["P000"].unit_cost == own.dropna().iloc[-1]  # the latest known, not the mean
    assert facts["P000"].unit_cost != pytest.approx(own.mean())
    table = costed.products.set_index("product_id")["unit_cost"]
    assert facts["P001"].unit_cost == table["P001"]
    assert facts["P003"].unit_cost == table["P003"]


def test_what_if_best_price_and_table_show_one_cost(costed: Dataset) -> None:
    fit = make_fit(model_for(costed))
    rows = {r.product_id: r for r in best_price_table(costed, fit, BestPriceTableRequest()).rows}
    for pid in ("P000", "P001", "P002", "P003"):
        scenario = what_if(costed, fit, WhatIfRequest(product_id=pid, n_draws=50))
        best = best_price(costed, fit, BestPriceRequest(product_id=pid, n_draws=50))
        cost = expected_cost(costed, pid)
        assert scenario.baseline_inputs.unit_cost == cost
        assert scenario.product.unit_cost == cost
        assert best.unit_cost == cost
        assert best.product.unit_cost == cost
        assert rows[pid].unit_cost == cost
        assert not rows[pid].cost_assumed


def test_a_start_date_inside_the_data_uses_the_cost_known_then(costed: Dataset) -> None:
    """Both pages use the cost of the latest day before the start, so they still agree."""
    fit = make_fit(model_for(costed))
    start = date(2025, 11, 1)
    cost = expected_cost(costed, "P002", pd.Timestamp(start))
    scenario = what_if(costed, fit, WhatIfRequest(product_id="P002", start_date=start))
    best = best_price(costed, fit, BestPriceRequest(product_id="P002", start_date=start))
    assert scenario.baseline_inputs.unit_cost == best.unit_cost == cost
    assert cost < expected_cost(costed, "P002")  # the cost has risen since
