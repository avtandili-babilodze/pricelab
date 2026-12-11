"""The shared scenario table and competitor summary (used by every model package)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from pricelab.models.demand import SCENARIO_COLUMNS, competitor_summary, scenario_from_history
from pricelab.schema import Dataset

D1, D2 = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")


def competitors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [D1, D1, D1, D2, D2],
            "competitor": pd.Series(["A", "B", "C", "A", "B"], dtype="str"),
            "product_id": pd.Series(["p1"] * 5, dtype="str"),
            "price": [100.0, 90.0, 95.0, 100.0, 80.0],
            "original_price": [100.0] * 5,
            "in_stock": [True, False, True, False, False],
        }
    )


def dataset(with_competitors: bool = True) -> Dataset:
    return Dataset(
        id="d1",
        name="t",
        source="upload",
        created_at=datetime(2025, 1, 3, tzinfo=UTC),
        own_sales=pd.DataFrame(
            {
                "date": [D1, D2],
                "product_id": pd.Series(["p1", "p1"], dtype="str"),
                "units_sold": [4.0, 2.0],
                "price": [99.0, 99.0],
                "original_price": [110.0, np.nan],
                "stock_on_hand": [10.0, 2.0],
            }
        ),
        products=pd.DataFrame({"product_id": pd.Series(["p1"], dtype="str"), "unit_cost": [60.0]}),
        calendar=pd.DataFrame(
            {"date": [D1, D1], "event": pd.Series(["new_year", "pre_new_year"], dtype="str")}
        ),
        competitor_prices=competitors() if with_competitors else None,
    )


def test_cheapest_in_stock_and_out_of_stock_share() -> None:
    summary = competitor_summary(competitors()).set_index("date")
    # Day 1: B (90) is out of stock, so the cheapest in-stock price is C's 95.
    assert summary.loc[D1, "competitor_price"] == 95.0
    assert summary.loc[D1, "competitor_out_of_stock_share"] == pytest.approx(1 / 3)
    # Day 2: nobody in stock: fall back to the cheapest listed price, share = 1.
    assert summary.loc[D2, "competitor_price"] == 80.0
    assert summary.loc[D2, "competitor_out_of_stock_share"] == 1.0


def test_scenario_from_history_columns_and_values() -> None:
    table = scenario_from_history(dataset())
    assert list(table.columns) == [*SCENARIO_COLUMNS, "units_sold", "stockout"]
    assert table["original_price"].tolist() == [110.0, 99.0]  # missing list price -> price
    assert table["stockout"].tolist() == [False, True]  # day 2 sold its whole stock
    assert table["cost"].tolist() == [60.0, 60.0]  # from products.unit_cost
    assert table["events"].tolist() == [("new_year", "pre_new_year"), ()]
    assert table["competitor_price"].tolist() == [95.0, 80.0]


def test_scenario_from_history_without_competitors() -> None:
    table = scenario_from_history(dataset(with_competitors=False))
    assert table["competitor_price"].isna().all()
    assert table["competitor_out_of_stock_share"].isna().all()
