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
