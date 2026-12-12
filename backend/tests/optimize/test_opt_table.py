"""The best-price table: coverage, per-row warnings, agreement with the single-product optimiser."""

from __future__ import annotations

import dataclasses
import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pricelab.errors import NotFound
from pricelab.optimize import best_price, best_price_table
from pricelab.schema import (
    BestPriceRequest,
    BestPriceTable,
    BestPriceTableRequest,
    Dataset,
    Guardrails,
)
from tests.optimize.opt_stand_in import StandInModel, make_dataset, make_fit, model_for


def table(data: Dataset, model: StandInModel, **request: object) -> BestPriceTable:
    return best_price_table(data, make_fit(model), BestPriceTableRequest(**request))  # type: ignore[arg-type]


def by_id(result: BestPriceTable) -> dict[str, object]:
    return {row.product_id: row for row in result.rows}


def test_every_product_gets_a_row_sorted_by_category(dataset: Dataset, model: StandInModel) -> None:
    result = table(dataset, model)
    assert len(result.rows) == dataset.products.shape[0]
    keys = [(row.category, row.product_id) for row in result.rows]
    assert keys == sorted(keys)
    for row in result.rows:
        assert row.recommended_price is not None
        assert row.range_lo <= row.recommended_price <= row.range_hi
        assert row.change_pct == pytest.approx(
            100 * (row.recommended_price / row.current_price - 1)
        )
    assert BestPriceTable.model_validate_json(result.model_dump_json()) == result


def test_category_filter_and_unknown_category(dataset: Dataset, model: StandInModel) -> None:
    tvs = table(dataset, model, category="tvs")
    assert tvs.rows
    assert {row.category for row in tvs.rows} == {"tvs"}
    with pytest.raises(NotFound):
        table(dataset, model, category="drones")


@pytest.mark.parametrize("elasticity", [-1.6, -2.5, -4.0])
def test_table_agrees_with_the_single_product_optimiser(elasticity: float) -> None:
    """The table's coarse grid + two parabolas vs. the single optimiser's fine grid + Brent.

    Measured worst relative difference: 2.9e-5 (12 products, 5 elasticities, 2 guardrails).
    """
    data = make_dataset(with_stock=False)
    model = model_for(data, elasticity=elasticity)
    guardrails = Guardrails(max_change_pct=40.0)
    rows = by_id(table(data, model, guardrails=guardrails))
    for pid in model.product_ids:
        single = best_price(
            data, make_fit(model), BestPriceRequest(product_id=pid, guardrails=guardrails)
        )
        row = rows[pid]
        assert row.recommended_price == pytest.approx(single.recommended_price, rel=5e-5)
        assert row.profit_change_pct == pytest.approx(single.profit_change_pct.mean, abs=0.05)
        if single.closed_form_price is not None and "at_guardrail" not in row.warning_codes:
            assert row.recommended_price == pytest.approx(single.closed_form_price, rel=5e-5)


def test_rows_that_cannot_be_optimised_are_marked(dataset: Dataset) -> None:
    products = dataset.products.copy()
    products.loc[products["product_id"] == "P002", "unit_cost"] = np.nan  # no cost
    products.loc[products["product_id"] == "P003", "unit_cost"] = 1e6  # floor above any price
    data = dataclasses.replace(dataset, products=products)
    full = model_for(data)
    keep = [i for i, pid in enumerate(full.product_ids) if pid != "P004"]
    partial = StandInModel(  # the fitted model never saw P004
        [full.product_ids[i] for i in keep],
        [data.products.set_index("product_id").at[full.product_ids[i], "category"] for i in keep],
        full.ref_prices[keep],
    )
    rows = by_id(table(data, partial))
    assert rows["P002"].warning_codes == ["no_cost"]
    assert rows["P002"].unit_cost is None
    assert rows["P003"].warning_codes == ["no_feasible_price"]
    assert rows["P004"].warning_codes == ["not_in_model"]
    for pid in ("P002", "P003", "P004"):
        assert rows[pid].recommended_price is None
        assert rows[pid].profit_change_pct is None
    assert rows["P000"].recommended_price is not None  # the rest of the chunk still works
    result = table(data, partial)
    assert {"no_cost", "no_feasible_price", "not_in_model"} <= {n.code for n in result.notices}


def test_product_without_history_before_the_start(dataset: Dataset, model: StandInModel) -> None:
    sales = dataset.own_sales
    late = (sales["product_id"] == "P005") & (sales["date"] < pd.Timestamp("2025-11-01"))
    data = dataclasses.replace(dataset, own_sales=sales.loc[~late])
    rows = by_id(table(data, model, start_date=date(2025, 10, 1)))
    assert rows["P005"].warning_codes == ["no_history_before_start"]
    assert rows["P005"].recommended_price is None
    assert rows["P000"].recommended_price is not None


def test_warning_codes_for_judgement_calls() -> None:
    data = make_dataset(with_stock=False)
    elastic = by_id(table(data, model_for(data, elasticity=-0.8)))  # no profit peak
    assert all(
        {"no_interior_optimum", "at_guardrail"} <= set(r.warning_codes) for r in elastic.values()
    )
    # Synthetic costs are 0.6 x list price, so with ε = −2 the optimum is 1.2 x list price:
    # above every observed price, i.e. an extrapolation wherever the guardrails allow it.
    wide = by_id(table(data, model_for(data, elasticity=-2.0), guardrails={"max_change_pct": 60}))
    assert all("extrapolation" in r.warning_codes for r in wide.values())


def test_two_hundred_products_take_seconds() -> None:
    """PLAN: the category table must stay interactive. 200 products, default 100 draws."""
    data = make_dataset(n_products=200, n_days=90, seed=3, categories=("a", "b", "c", "d"))
    model = model_for(data)
    start = time.perf_counter()
    result = table(data, model)
    seconds = time.perf_counter() - start
    assert len(result.rows) == 200
    assert all(row.recommended_price is not None for row in result.rows)
    assert seconds < 5.0, f"200-product table took {seconds:.2f} s"


# --------------------------------------------------------------------------- assumed costs


def list_price_dataset() -> Dataset:
    """Like the real sample: no costs, prices as shares of a list price of 1 (no currency)."""
    data = make_dataset(with_cost=False, with_stock=False, with_competitors=False)
    sales = data.own_sales.copy()
    sales["price"] = (sales["price"] / sales["original_price"]).round(3)
    sales["original_price"] = 1.0
    return dataclasses.replace(data, own_sales=sales, price_unit="share_of_list_price")


def test_default_cost_share_fills_only_missing_costs(dataset: Dataset) -> None:
    """A product without a cost gets share × its latest list price; the others keep theirs."""
    products = dataset.products.copy()
    products.loc[products["product_id"] == "P002", "unit_cost"] = np.nan
    data = dataclasses.replace(dataset, products=products)
    model = model_for(data)
    without = by_id(table(data, model))
    assert without["P002"].warning_codes == ["no_cost"]
    assert "cost_assumed" not in {n.code for n in table(data, model).notices}

    result = table(data, model, default_cost_share=0.5)
    rows = by_id(result)
    sales = data.own_sales.loc[data.own_sales["product_id"] == "P002"].sort_values("date")
    assert rows["P002"].unit_cost == pytest.approx(0.5 * sales["original_price"].iloc[-1])
    assert rows["P002"].cost_assumed
    assert rows["P002"].recommended_price is not None
    assert "no_cost" not in rows["P002"].warning_codes
    data_costs = data.products.set_index("product_id")["unit_cost"]
    for pid in ("P000", "P001", "P003"):
        assert not rows[pid].cost_assumed
        assert rows[pid].unit_cost == data_costs[pid]
        assert rows[pid] == without[pid]  # the share changes nothing for them
    notice = next(n for n in result.notices if n.code == "cost_assumed")
    assert notice.level == "info"
    assert notice.message == (
        "1 of 6 products has no unit cost in the data, so its unit cost is assumed to be 50% of "
        "its list price."
    )


def test_list_price_data_without_costs_gets_a_table_with_a_cost_share() -> None:
    """The real sample's shape: without a cost share nothing can be priced; with 0.6, all can."""
    data = list_price_dataset()
    model = model_for(data, elasticity=-2.5)  # its reference prices are the list price, 1
    assert all(r.warning_codes == ["no_cost"] for r in table(data, model).rows)

    result = table(data, model, default_cost_share=0.6)
    for row in result.rows:
        assert row.cost_assumed
        assert row.unit_cost == pytest.approx(0.6)
        assert row.recommended_price is not None
        assert row.range_lo <= row.recommended_price <= row.range_hi
    notice = next(n for n in result.notices if n.code == "cost_assumed")
    assert notice.message == (
        "The data has no unit costs, so each product's unit cost is assumed to be 60% of its "
        "list price."
    )
    assert BestPriceTable.model_validate_json(result.model_dump_json()) == result


def test_product_sold_at_its_cost_today_gets_no_percentage() -> None:
    """Today's price equals the assumed cost: zero profit, so no percentage, but a price."""
    data = list_price_dataset()
    sales = data.own_sales.copy()
    last = sales.loc[sales["product_id"] == "P001", "date"].idxmax()
    sales.loc[last, "price"] = 0.6
    data = dataclasses.replace(data, own_sales=sales)
    result = table(data, model_for(data, elasticity=-2.5), default_cost_share=0.6)
    row = by_id(result)["P001"]
    assert row.current_price == row.unit_cost == 0.6
    assert row.profit_change_pct is None
    assert row.recommended_price is not None
    assert row.recommended_price > row.current_price
    assert "zero_current_profit" in row.warning_codes
    assert "current_loss" not in row.warning_codes
    notice = next(n for n in result.notices if n.code == "zero_current_profit")
    assert notice.message.startswith("1 of 6 products is sold at its unit cost today")


def test_product_without_history_shows_the_assumed_cost(dataset: Dataset) -> None:
    data = list_price_dataset()
    sales = data.own_sales
    late = (sales["product_id"] == "P005") & (sales["date"] < pd.Timestamp("2025-11-01"))
    data = dataclasses.replace(data, own_sales=sales.loc[~late])
    rows = by_id(table(data, model_for(data), start_date=date(2025, 10, 1), default_cost_share=0.5))
    assert rows["P005"].warning_codes == ["no_history_before_start"]
    assert rows["P005"].unit_cost == pytest.approx(0.5)
    assert rows["P005"].cost_assumed


def test_elasticity_close_to_minus_one_is_marked() -> None:
    data = make_dataset(with_stock=False)
    fragile = table(data, model_for(data, elasticity=-1.4))
    assert all("near_unit_elastic" in r.warning_codes for r in fragile.rows)
    notice = next(n for n in fragile.notices if n.code == "near_unit_elastic")
    assert notice.level == "warning"
    assert notice.message.startswith("6 of 6 products have an elasticity between -1.75 and -1")
    sturdy = table(data, model_for(data, elasticity=-2.0))
    assert not any("near_unit_elastic" in r.warning_codes for r in sturdy.rows)
    inelastic = table(data, model_for(data, elasticity=-0.8))  # no peak: the other code
    assert not any("near_unit_elastic" in r.warning_codes for r in inelastic.rows)


def test_table_notices_agree_with_their_counts(dataset: Dataset) -> None:
    products = dataset.products.copy()
    products.loc[products["product_id"].isin(["P002", "P004"]), "unit_cost"] = np.nan
    data = dataclasses.replace(dataset, products=products)
    one = dataclasses.replace(
        dataset,
        products=dataset.products.assign(
            unit_cost=np.where(dataset.products["product_id"] == "P002", np.nan, 1.0)
        ),
    )
    assert next(n for n in table(data, model_for(data)).notices if n.code == "no_cost").message == (
        "2 of 6 products have no unit cost, so no recommendation."
    )
    assert next(n for n in table(one, model_for(one)).notices if n.code == "no_cost").message == (
        "1 of 6 products has no unit cost, so no recommendation."
    )
