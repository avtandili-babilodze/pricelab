"""Guessing the column mapping from names and content."""

from __future__ import annotations

import pandas as pd

from pricelab.ingest.mapping import MIN_CONFIDENCE, guess_mapping, name_score, normalise_name
from pricelab.schema import COMPETITOR_PRICES, OWN_SALES, PRODUCTS


def guess(spec, frame: pd.DataFrame) -> dict[str, tuple[str | None, float]]:
    return {m.target: (m.source, m.confidence) for m in guess_mapping(spec, frame)}


def sales_frame(columns: dict[str, list[object]]) -> pd.DataFrame:
    return pd.DataFrame(columns, dtype=object)


def test_normalise_name() -> None:
    assert normalise_name("SalePrice (GEL)") == "sale_price_gel"
    assert normalise_name("  Unit-Cost ") == "unit_cost"
    assert normalise_name("ProductID") == "product_id"
    assert normalise_name("Café") == "cafe"
    assert normalise_name("Старая цена") == "старая_цена"


def test_name_score_levels() -> None:
    price = OWN_SALES.column("price")
    assert name_score(price, "price") == 1.0
    assert name_score(price, "sale_price") == 0.9  # schema synonym
    assert 0.6 < name_score(price, "unit_price_gel") < 0.9  # synonym words inside the name
    assert 0 < name_score(price, "prise") < 0.75  # typo: fuzzy match
    assert name_score(price, "brand") == 0.0


def test_typical_english_export() -> None:
    frame = sales_frame(
        {
            "Date": ["2025-01-01", "2025-01-02"],
            "SKU": ["A", "B"],
            "Qty": ["3", "4"],
            "Sale Price": ["9.5", "10"],
            "List Price": ["10", "10"],
            "Stock": ["12", "8"],
            "Store": ["Mall", "Mall"],
        }
    )
    mapping = guess(OWN_SALES, frame)
    assert mapping["date"] == ("Date", 1.0)
    assert mapping["product_id"][0] == "SKU"
    assert mapping["units_sold"][0] == "Qty"
    assert mapping["price"][0] == "Sale Price"
    assert mapping["original_price"][0] == "List Price"
    assert mapping["stock_on_hand"][0] == "Stock"
    assert mapping["cost"] == (None, 0.0)
    assert mapping["stockout"] == (None, 0.0)


def test_never_maps_two_targets_to_one_source() -> None:
    # "Old Price" names original_price but also contains the word "price".
    frame = sales_frame({"Day": ["2025-01-01"], "Item": ["A"], "Units": ["1"], "Old Price": ["5"]})
    mapping = guess(OWN_SALES, frame)
    sources = [s for s, _ in mapping.values() if s is not None]
    assert len(sources) == len(set(sources))
    assert mapping["original_price"][0] == "Old Price"
    assert mapping["price"][0] is None


def test_camel_case_and_typos() -> None:
    frame = sales_frame(
        {"SaleDate": ["2025-01-01"], "ProductID": ["A"], "Quantity": ["2"], "Prise": ["5"]}
    )
    mapping = guess(OWN_SALES, frame)
    assert mapping["product_id"][0] == "ProductID"
    assert mapping["units_sold"][0] == "Quantity"
    assert mapping["price"][0] == "Prise"
    assert mapping["date"][0] == "SaleDate"


def test_content_vetoes_a_misleading_name() -> None:
    # A "Stock" column holding yes/no is not a stock level.
    frame = sales_frame(
        {"Date": ["2025-01-01"] * 4, "SKU": list("ABCD"), "Qty": ["1"] * 4, "Price": ["5"] * 4}
        | {"Stock": ["yes", "no", "yes", "yes"]}
    )
    mapping = guess(OWN_SALES, frame)
    assert mapping["stock_on_hand"][0] is None
    assert mapping["stockout"][0] is None  # "yes" in a column called Stock means *in* stock


def test_content_only_date_hint() -> None:
    frame = sales_frame({"When": ["05.01.2025", "06.01.2025"], "SKU": ["A", "A"]})
    source, confidence = guess(OWN_SALES, frame)["date"]
    assert source == "When"
    assert MIN_CONFIDENCE <= confidence < 0.9


def test_stock_phrases_map_to_competitor_in_stock() -> None:
    frame = sales_frame(
        {
            "Scraped at": ["2025-01-01 10:00"],
            "Shop": ["Rival"],
            "SKU": ["A"],
            "Current price": ["99"],
            "Status": ["out of stock"],
        }
    )
    mapping = guess(COMPETITOR_PRICES, frame)
    assert mapping["competitor"][0] == "Shop"
    assert mapping["date"][0] == "Scraped at"
    assert mapping["price"][0] == "Current price"
    assert mapping["in_stock"][0] == "Status"


def test_products_table_and_georgian_headers() -> None:
    frame = sales_frame(
        {"კოდი": ["A"], "კატეგორია": ["TVs"], "ბრენდი": ["X"], "დასახელება": ["55 inch TV"]}
    )
    mapping = guess(PRODUCTS, frame)
    assert mapping["product_id"][0] == "კოდი"
    assert mapping["category"][0] == "კატეგორია"
    assert mapping["brand"][0] == "ბრენდი"
    assert mapping["name"][0] == "დასახელება"


def test_empty_frame_maps_nothing() -> None:
    mapping = guess(OWN_SALES, pd.DataFrame())
    assert all(source is None for source, _ in mapping.values())
