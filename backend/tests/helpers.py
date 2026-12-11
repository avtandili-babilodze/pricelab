"""Small builders shared by the main session's tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from pricelab.api.examples import example_path
from pricelab.schema import Dataset


def example_json(operation_id: str) -> Any:
    return json.loads(example_path(operation_id).read_text("utf-8"))


def tiny_dataset(dataset_id: str, *, source: str = "upload") -> Dataset:
    """Two days of one product: the smallest dataset that passes `Dataset.check()`."""
    dates = pd.to_datetime(["2025-01-01", "2025-01-02"])
    return Dataset(
        id=dataset_id,
        name="tiny",
        source=source,  # type: ignore[arg-type]
        created_at=datetime(2025, 1, 3, tzinfo=UTC),
        own_sales=pd.DataFrame(
            {
                "date": dates,
                "product_id": pd.Series(["p1", "p1"], dtype="str"),
                "units_sold": [3.0, 0.0],
                "price": [10.0, 9.0],
                "original_price": [10.0, 10.0],
                "stock_on_hand": [5.0, 0.0],
            }
        ),
        products=pd.DataFrame(
            {
                "product_id": pd.Series(["p1"], dtype="str"),
                "category": pd.Series(["all"], dtype="str"),
            }
        ),
        calendar=pd.DataFrame(
            {"date": pd.to_datetime(["2025-01-01"]), "event": pd.Series(["new_year"], dtype="str")}
        ),
    )
