"""Datasets and results survive a round trip through the on-disk store."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from pricelab.api.examples import example_path
from pricelab.errors import NotFound
from pricelab.schema import Dataset, DriversResult, SchemaError, SimulationConfig, WhatIfResult
from pricelab.store import Store, new_id


def tiny_dataset(dataset_id: str) -> Dataset:
    dates = pd.to_datetime(["2025-01-01", "2025-01-02"])
    return Dataset(
        id=dataset_id,
        name="tiny",
        source="upload",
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


def test_dataset_round_trip(tmp_data_dir: Path) -> None:
    store = Store(tmp_data_dir / "cache")
    ds = tiny_dataset(new_id())
    store.save_dataset(ds)
    fresh = Store(tmp_data_dir / "cache")  # new instance: nothing in memory
    loaded = fresh.load_dataset(ds.id)
    pd.testing.assert_frame_equal(loaded.own_sales, ds.own_sales)
    assert loaded.name == "tiny"
    assert loaded.competitor_prices is None
    assert fresh.list_dataset_ids() == [ds.id]


def test_capabilities_of_tiny_dataset() -> None:
    caps = tiny_dataset("x1").capabilities()
    assert caps.has_stock
    assert caps.has_events
    assert not caps.has_competitors
    assert not caps.has_cost
    assert not caps.has_truth


def test_invalid_dataset_is_rejected(tmp_data_dir: Path) -> None:
    ds = tiny_dataset("bad1")
    ds.own_sales = ds.own_sales.drop(columns=["price"])
    with pytest.raises(SchemaError, match="price"):
        Store(tmp_data_dir / "cache").save_dataset(ds)


def test_delete_and_missing_dataset(tmp_data_dir: Path) -> None:
    store = Store(tmp_data_dir / "cache")
    ds = tiny_dataset("gone1")
    store.save_dataset(ds)
    store.delete_dataset(ds.id)
    with pytest.raises(NotFound):
        store.load_dataset(ds.id)
    with pytest.raises(NotFound):
        store.load_dataset("../escape")


def test_results_round_trip(tmp_data_dir: Path) -> None:
    store = Store(tmp_data_dir / "cache")
    ds = tiny_dataset("res1")
    store.save_dataset(ds)
    drivers = DriversResult.model_validate_json(example_path("get_drivers").read_text("utf-8"))
    assert store.load_result(ds.id, "drivers", DriversResult) is None
    store.save_result(ds.id, "drivers", drivers)
    assert store.load_result(ds.id, "drivers", DriversResult) == drivers
    assert store.result_updated_at(ds.id, "drivers") is not None


def test_what_ifs_keep_the_newest_ten(tmp_data_dir: Path) -> None:
    store = Store(tmp_data_dir / "cache")
    store.save_dataset(tiny_dataset("wi1"))
    base = WhatIfResult.model_validate(json.loads(example_path("run_what_if").read_text("utf-8")))
    for days in range(1, 13):
        store.add_what_if(
            "wi1", base.model_copy(update={"inputs": base.inputs.model_copy(update={"days": days})})
        )
    kept = store.load_what_ifs("wi1")
    assert len(kept) == 10
    assert kept[0].inputs.days == 12


def test_truth_is_stored_with_simulated_data(tmp_data_dir: Path) -> None:
    from pricelab.schema import SimulationTruth

    store = Store(tmp_data_dir / "cache")
    ds = tiny_dataset("sim1")
    ds.source = "simulated"
    ds.truth = SimulationTruth.model_validate_json(example_path("get_truth").read_text("utf-8"))
    store.save_dataset(ds)
    loaded = Store(tmp_data_dir / "cache").load_dataset("sim1")
    assert loaded.truth is not None
    assert loaded.truth.config == SimulationConfig()
