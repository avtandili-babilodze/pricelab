"""Building a Dataset from uploads: fixes applied, defaults filled, schema respected."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pricelab import ingest
from pricelab.errors import ValidationFailed
from pricelab.schema import Dataset
from pricelab.store import Store
from tests.ingest.messy_files import (
    SALES_MAPPING,
    csv_bytes,
    request,
    sales_rows,
    semicolon_cp1251_csv,
    upload,
    xlsx_two_sheets,
)

MINIMAL = {"date": "Date", "product_id": "SKU", "units_sold": "Qty", "price": "Sale Price"}


def build(tmp_path: Path, *tables) -> Dataset:
    dataset = ingest.build_dataset(tmp_path, request(*tables), dataset_id="ds1")
    dataset.check()  # raises SchemaError if any table breaks its spec
    return dataset


def test_minimal_upload_gets_every_default(tmp_path: Path) -> None:
    fid = upload(tmp_path, "s.csv", csv_bytes(sales_rows({"A": 40, "B": 40})))
    ds = build(tmp_path, (fid, "own_sales", MINIMAL))
    sales = ds.own_sales
    assert ds.source == "upload"
    assert ds.id == "ds1"
    assert ds.frequency == "daily"
    assert list(sales.columns) == ["date", "product_id", "units_sold", "price", "original_price"]
    assert sales["date"].dtype == "datetime64[ns]"
    assert (sales["original_price"] == sales["price"]).all()  # no list price: no discount
    assert sales["date"].is_monotonic_increasing
    assert ds.products.to_dict("list") == {
        "product_id": ["A", "B"],
        "category": ["all", "all"],
        "name": ["A", "B"],
    }
    assert ds.calendar["date"].dtype == "datetime64[ns]"
    assert "new_year" in set(ds.calendar["event"])  # built-in Georgian calendar
    assert ds.calendar["date"].between("2025-01-01", "2025-02-09").all()
    assert ds.competitor_prices is None
    caps = ds.capabilities()
    assert not caps.has_stock
    assert caps.has_events


def test_stockout_is_derived_from_stock(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    rows[7]["Qty"], rows[7]["Stock"] = 4, 4  # sold everything: a stockout
    rows[8]["Qty"], rows[8]["Stock"] = 0, 0  # nothing to sell: a stockout
    fid = upload(tmp_path, "s.csv", csv_bytes(rows))
    ds = build(tmp_path, (fid, "own_sales", SALES_MAPPING))
    assert ds.own_sales["stockout"].dtype == bool
    assert ds.own_sales["stockout"].sum() == 2
    assert ds.capabilities().has_stock


def test_given_stockout_flags_win(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    for i, row in enumerate(rows):
        row["Availability"] = "sold out" if i in (3, 9) else "in stock"
    fid = upload(tmp_path, "s.csv", csv_bytes(rows))
    ds = build(tmp_path, (fid, "own_sales", {**MINIMAL, "stockout": "Availability"}))
    assert ds.own_sales["stockout"].tolist().count(True) == 2


def test_fixes_are_applied_and_noted(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    rows[1]["Sale Price"] = 120  # above the list price of 100
    rows[2]["Sale Price"] = 0  # dropped
    rows.append(dict(rows[5]))  # exact copy: dropped
    rows.append(dict(rows[6]) | {"Qty": 3, "Sale Price": 80})  # conflicting: combined
    fid = upload(tmp_path, "s.csv", csv_bytes(rows))
    ds = build(tmp_path, (fid, "own_sales", SALES_MAPPING))
    sales = ds.own_sales.set_index("date")
    assert len(ds.own_sales) == 39
    assert sales.loc["2025-01-02", "original_price"] == 120
    combined = sales.loc["2025-01-07"]
    original_units = rows[6]["Qty"]
    assert combined["units_sold"] == original_units + 3
    expected_price = (original_units * rows[6]["Sale Price"] + 3 * 80) / (original_units + 3)
    assert combined["price"] == pytest.approx(expected_price)
    assert combined["price"] <= combined["original_price"]
    notes = " ".join(ds.notes)
    assert "Imported own sales from s.csv" in notes
    assert "1 row is an exact copy of another row; the copy is dropped" in notes
    assert "negative discount" in notes


def test_validation_errors_block_the_build(tmp_path: Path) -> None:
    fid = upload(tmp_path, "s.csv", csv_bytes(sales_rows({"A": 40})))
    with pytest.raises(ValidationFailed, match="price"):
        ingest.build_dataset(
            tmp_path, request((fid, "own_sales", {**MINIMAL, "price": None})), dataset_id="x"
        )


def test_european_csv_builds(tmp_path: Path) -> None:
    fid = upload(tmp_path, "export.csv", semicolon_cp1251_csv())
    preview = ingest.preview_upload(tmp_path, fid, "own_sales")
    mapping = {m.target: m.source for m in preview.mapping}
    ds = build(tmp_path, (fid, "own_sales", mapping))
    sales = ds.own_sales
    assert sales["price"].tolist()[:2] == [1169.10, 1299.00]
    assert sales["date"].iloc[12] == pd.Timestamp("2025-01-13")  # 13.01.2025, day first
    assert sales["stock_on_hand"].iloc[0] == 40


def test_excel_upload_builds(tmp_path: Path) -> None:
    fid = upload(tmp_path, "book.xlsx", xlsx_two_sheets(tmp_path / "book.xlsx"))
    ds = build(tmp_path, (fid, "own_sales", SALES_MAPPING))  # sheet=None: the "Sales" sheet
    assert len(ds.own_sales) == 35
    assert ds.own_sales["price"].min() == 90


def test_two_files_for_one_table_are_combined(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    first = upload(tmp_path, "jan.csv", csv_bytes(rows[:20]))
    second = upload(tmp_path, "feb.csv", csv_bytes(rows[20:]))
    ds = build(tmp_path, (first, "own_sales", SALES_MAPPING), (second, "own_sales", SALES_MAPPING))
    assert len(ds.own_sales) == 40
    assert "Imported own sales from jan.csv and feb.csv." in ds.notes[0]


def test_full_import_with_every_table(tmp_path: Path) -> None:
    sales = upload(tmp_path, "sales.csv", csv_bytes(sales_rows({"A": 40, "B": 40})))
    comp_rows = [
        # Two price checks on one day, one of them out of stock: averaged, in stock at any check.
        {"when": "2025-01-01 09:00", "shop": "Rival", "sku": "A", "price": "95", "status": "yes"},
        {"when": "2025-01-01 18:00", "shop": "Rival", "sku": "A", "price": "85", "status": "no"},
        {"when": "2025-01-02 09:00", "shop": "Rival", "sku": "A", "price": "90", "status": "no"},
        {"when": "2025-01-02 09:00", "shop": "Other", "sku": "B", "price": "-1", "status": "yes"},
    ]
    comp = upload(tmp_path, "comp.csv", csv_bytes(comp_rows))
    prods = upload(
        tmp_path,
        "products.csv",
        csv_bytes(
            [
                {"sku": "A", "cat": "TVs", "title": "55 inch TV", "cost": "700"},
                {"sku": "B", "cat": "", "title": "", "cost": "0"},
            ]
        ),
    )
    cal = upload(
        tmp_path,
        "cal.csv",
        csv_bytes(
            [
                {"day": "2025-01-01", "holiday": "New Year", "type": "Public holiday"},
                {"day": "2025-01-20", "holiday": "Winter Sale", "type": ""},
                {"day": "2025-01-20", "holiday": "Winter Sale", "type": ""},
            ]
        ),
    )
    ds = build(
        tmp_path,
        (sales, "own_sales", SALES_MAPPING),
        (
            comp,
            "competitor_prices",
            {
                "date": "when",
                "competitor": "shop",
                "product_id": "sku",
                "price": "price",
                "in_stock": "status",
            },
        ),
        (prods, "products", {"product_id": "sku", "category": "cat", "name": "title"} | {}),
        (cal, "calendar", {"date": "day", "event": "holiday", "kind": "type"}),
    )
    comp_table = ds.competitor_prices
    assert comp_table is not None
    assert len(comp_table) == 2  # the negative price is dropped, the two checks combined
    first = comp_table.iloc[0]
    assert first["price"] == 90.0
    assert bool(first["in_stock"])
    assert not bool(comp_table.iloc[1]["in_stock"])
    assert (comp_table["original_price"] == comp_table["price"]).all()
    products = ds.products.set_index("product_id")
    assert products.loc["A", "category"] == "TVs"
    assert products.loc["B", "category"] == "Uncategorised"
    assert products.loc["B", "name"] == "B"
    assert ds.calendar.to_dict("list") == {
        "date": [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-20")],
        "event": ["new_year", "winter_sale"],
        "kind": ["holiday", "retail"],
    }
    assert ds.capabilities().has_competitors


def test_unit_cost_from_products_gives_cost_capability(tmp_path: Path) -> None:
    sales = upload(tmp_path, "sales.csv", csv_bytes(sales_rows({"A": 40})))
    prods = upload(tmp_path, "p.csv", csv_bytes([{"sku": "A", "cost": "1 250,00"}]))
    ds = build(
        tmp_path,
        (sales, "own_sales", SALES_MAPPING),
        (prods, "products", {"product_id": "sku", "unit_cost": "cost"}),
    )
    assert ds.products["unit_cost"].tolist() == [1250.0]
    assert ds.products["category"].tolist() == ["all"]
    assert ds.capabilities().has_cost


def test_built_dataset_survives_the_store(tmp_path: Path) -> None:
    fid = upload(tmp_path, "s.csv", csv_bytes(sales_rows({"A": 40})))
    ds = build(tmp_path, (fid, "own_sales", SALES_MAPPING))
    store = Store(tmp_path / "cache")
    store.save_dataset(ds)
    loaded = Store(tmp_path / "cache").load_dataset(ds.id)
    pd.testing.assert_frame_equal(loaded.own_sales, ds.own_sales)
    pd.testing.assert_frame_equal(loaded.calendar, ds.calendar)
    assert loaded.notes == ds.notes
    assert np.isfinite(loaded.own_sales.select_dtypes("number").to_numpy()).all()
