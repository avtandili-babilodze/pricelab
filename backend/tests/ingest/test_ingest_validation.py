"""The validation report: one test per rule, plus frequency detection and degraded mode."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pricelab import ingest
from pricelab.errors import InvalidInput, NotFound, ValidationFailed
from pricelab.schema import ValidationIssue, ValidationReport
from tests.ingest.messy_files import (
    SALES_MAPPING,
    csv_bytes,
    days,
    request,
    sales_rows,
    upload,
)


def validate(tmp_path: Path, rows: list[dict[str, object]], mapping=None) -> ValidationReport:
    fid = upload(tmp_path, "sales.csv", csv_bytes(rows))
    return ingest.validate_import(tmp_path, request((fid, "own_sales", mapping or SALES_MAPPING)))


def issues(report: ValidationReport, code: str) -> list[ValidationIssue]:
    return [issue for issue in report.issues if issue.code == code]


def only(report: ValidationReport, code: str) -> ValidationIssue:
    found = issues(report, code)
    assert len(found) == 1, report.issues
    return found[0]


def test_clean_data_has_no_issues(tmp_path: Path) -> None:
    report = validate(tmp_path, sales_rows({"A": 40, "B": 40}))
    assert report.ok
    assert report.issues == []
    assert report.frequency == "daily"
    assert report.n_rows == {"own_sales": 80}
    assert report.n_products == 2
    assert str(report.date_start) == "2025-01-01"
    assert str(report.date_end) == "2025-02-09"
    assert report.capabilities.has_stock
    assert report.capabilities.has_events  # New Year from the built-in calendar
    assert not report.capabilities.has_competitors


def test_unmapped_required_column_is_an_error(tmp_path: Path) -> None:
    mapping = {**SALES_MAPPING, "price": None}
    report = validate(tmp_path, sales_rows({"A": 40}), mapping)
    assert not report.ok
    issue = only(report, "unmapped_required")
    assert issue.severity == "error"
    assert "price" in issue.message


def test_unreadable_values_are_dropped_with_warnings(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    rows[3]["Sale Price"] = "abc"
    report = validate(tmp_path, rows)
    assert report.ok
    unreadable = only(report, "unparseable_values")
    assert unreadable.severity == "warning"
    assert unreadable.examples == ["abc"]
    missing = only(report, "missing_values")
    assert missing.column == "price"
    assert missing.count == 1
    assert "dropped" in missing.message


def test_wholly_unreadable_required_column_is_an_error(tmp_path: Path) -> None:
    mapping = {**SALES_MAPPING, "price": "SKU"}  # letters cannot be prices
    report = validate(tmp_path, sales_rows({"A": 40}), mapping)
    assert not report.ok
    assert only(report, "unparseable_values").severity == "error"


def test_missing_units_are_dropped(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    rows[5]["Qty"] = ""
    rows[6]["Qty"] = None
    issue = only(validate(tmp_path, rows), "missing_values")
    assert issue.count == 2
    assert issue.column == "units_sold"
    assert issue.examples[0].startswith("2025-01-06 / A")


def test_negative_units_and_stock(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    rows[2]["Qty"] = -3
    rows[4]["Stock"] = -1
    report = validate(tmp_path, rows)
    by_column = {i.column: i for i in issues(report, "negative_values")}
    assert "dropped" in by_column["units_sold"].message
    assert "unknown" in by_column["stock_on_hand"].message


def test_non_positive_price(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    rows[1]["Sale Price"] = 0
    rows[2]["Sale Price"] = -5
    issue = only(validate(tmp_path, rows), "non_positive_price")
    assert issue.severity == "warning"
    assert issue.count == 2


def test_price_above_original(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    rows[1]["Sale Price"] = 120  # list price is 100
    issue = only(validate(tmp_path, rows), "price_above_original")
    assert issue.count == 1
    assert "swapped" not in issue.message


def test_price_above_original_in_most_rows_hints_at_swapped_columns(tmp_path: Path) -> None:
    mapping = {**SALES_MAPPING, "price": "List Price", "original_price": "Sale Price"}
    issue = only(validate(tmp_path, sales_rows({"A": 40}), mapping), "price_above_original")
    assert "swapped" in issue.message


def test_exact_duplicates_are_dropped(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40, "B": 40})
    rows += [dict(rows[3]), dict(rows[50])]
    issue = only(validate(tmp_path, rows), "duplicate_rows")
    assert issue.count == 2
    assert "exact copies" in issue.message


def test_conflicting_duplicates_are_combined(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    extra = dict(rows[3]) | {"Qty": 7}
    report = validate(tmp_path, [*rows, extra])
    issue = only(report, "duplicate_rows")
    assert "combined" in issue.message
    assert issue.count == 2


def test_fine_grained_files_are_summed(tmp_path: Path) -> None:
    # The same product-days for two stores: every key appears twice, identical rows included.
    rows = sales_rows({"A": 40})
    report = validate(tmp_path, rows + [dict(r) for r in rows])
    issue = only(report, "duplicate_rows")
    assert "one row per store" in issue.message
    assert report.ok


def test_date_gaps_global_and_per_product(tmp_path: Path) -> None:
    rows = [r for r in sales_rows({"A": 40, "B": 40}) if r["Date"] != "2025-01-10"]
    rows = [r for r in rows if not (r["SKU"] == "B" and r["Date"] in {"2025-01-20", "2025-01-21"})]
    gaps = issues(validate(tmp_path, rows), "date_gaps")
    assert len(gaps) == 2
    closed, missing = gaps
    assert closed.examples == ["2025-01-10"]
    assert "any product" in closed.message
    assert missing.count == 2
    assert missing.examples == ["B: 2 days"]
    assert "units_sold = 0" in missing.message


def test_too_little_data_is_info(tmp_path: Path) -> None:
    issue = only(validate(tmp_path, sales_rows({"A": 40, "NEW": 5})), "too_little_data")
    assert issue.severity == "info"
    assert issue.examples == ["NEW"]


def test_mixed_frequency(tmp_path: Path) -> None:
    weekly = [
        r | {"SKU": "W", "Date": d.isoformat()}
        for r, d in zip(sales_rows({"W": 6}), days(6, step=7), strict=True)
    ]
    report = validate(tmp_path, sales_rows({"A": 40, "B": 40}) + weekly)
    assert report.frequency == "daily"
    issue = only(report, "mixed_frequency")
    assert issue.examples == ["W"]


def test_weekly_frequency(tmp_path: Path) -> None:
    rows = sales_rows({"A": 20})
    for row, day in zip(rows, days(20, step=7), strict=True):
        row["Date"] = day.isoformat()
    report = validate(tmp_path, rows)
    assert report.frequency == "weekly"
    assert issues(report, "date_gaps") == []


def test_irregular_frequency(tmp_path: Path) -> None:
    rows = sales_rows({"A": 20})
    for row, day in zip(rows, days(20, step=3), strict=True):
        row["Date"] = day.isoformat()
    report = validate(tmp_path, rows)
    assert report.frequency == "irregular"
    assert "irregular" in only(report, "other").message


def test_ambiguous_date_order_is_reported(tmp_path: Path) -> None:
    rows = sales_rows({"A": 12})
    for row, day in zip(rows, days(12), strict=True):
        row["Date"] = f"{day:%m/%d/%Y}"  # month first, every day <= 12
    report = validate(tmp_path, rows)
    issue = only(report, "other")
    assert issue.severity == "info"
    assert "month first" in issue.message
    assert str(report.date_end) == "2025-01-12"


def test_closing_stock_is_detected_and_converted(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    for row in rows:
        row["Stock"] = 0 if int(row["Qty"]) > 0 else 5  # sold out at the end of selling days
    report = validate(tmp_path, rows)
    issue = only(report, "other")
    assert "closing stock" in issue.message


def test_underdispersed_units_are_flagged(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40, "B": 40})
    for row in rows:
        row["Qty"] = int(row["Qty"]) / 10  # e.g. sales in tens of items
    issue = only(validate(tmp_path, rows), "other")
    assert issue.severity == "warning"
    assert "larger unit" in issue.message
    assert "Nothing is changed" in issue.message


def test_unknown_products_in_other_tables(tmp_path: Path) -> None:
    sales = upload(tmp_path, "sales.csv", csv_bytes(sales_rows({"A": 40})))
    comp = upload(
        tmp_path,
        "comp.csv",
        csv_bytes(
            [
                {"date": "2025-01-01", "shop": "R1", "sku": "A", "price": 95},
                {"date": "2025-01-01", "shop": "R1", "sku": "Z", "price": 50},
            ]
        ),
    )
    prods = upload(
        tmp_path, "p.csv", csv_bytes([{"sku": "A", "cat": "TVs"}, {"sku": "Q", "cat": "TVs"}])
    )
    report = ingest.validate_import(
        tmp_path,
        request(
            (sales, "own_sales", SALES_MAPPING),
            (
                comp,
                "competitor_prices",
                {"date": "date", "competitor": "shop", "product_id": "sku", "price": "price"},
            ),
            (prods, "products", {"product_id": "sku", "category": "cat"}),
        ),
    )
    by_table = {i.table: i for i in issues(report, "unknown_products")}
    assert by_table["competitor_prices"].severity == "warning"
    assert by_table["competitor_prices"].examples == ["Z"]
    assert by_table["products"].severity == "info"
    assert by_table["products"].examples == ["Q"]
    assert report.capabilities.has_competitors
    assert report.n_rows == {"own_sales": 40, "competitor_prices": 2, "products": 2}


def test_degraded_mode_sentences(tmp_path: Path) -> None:
    mapping = {"date": "Date", "product_id": "SKU", "units_sold": "Qty", "price": "Sale Price"}
    report = validate(tmp_path, sales_rows({"A": 40}), mapping)
    assert report.ok
    text = " ".join(report.degraded)
    for phrase in (
        "No competitor data",
        "No stock data",
        "No cost data",
        "No original (list) price",
        "No products table",
        "No calendar uploaded",
    ):
        assert phrase in text
    caps = report.capabilities
    assert not caps.has_stock
    assert not caps.has_cost
    assert not caps.has_competitors


def test_no_sales_table_is_an_error(tmp_path: Path) -> None:
    prods = upload(tmp_path, "p.csv", csv_bytes([{"sku": "A", "cat": "TVs"}]))
    report = ingest.validate_import(
        tmp_path, request((prods, "products", {"product_id": "sku", "category": "cat"}))
    )
    assert not report.ok
    assert "No sales table" in only(report, "unmapped_required").message
    assert report.n_products == 0


def test_a_single_date_is_an_error(tmp_path: Path) -> None:
    rows = [r | {"Date": "2025-01-01"} for r in sales_rows({"A": 1, "B": 1})]
    report = validate(tmp_path, rows)
    assert not report.ok
    assert only(report, "too_little_data").severity == "error"
    fid = upload(tmp_path, "s.csv", csv_bytes(rows))
    with pytest.raises(ValidationFailed, match="at least two dates"):
        ingest.build_dataset(tmp_path, request((fid, "own_sales", SALES_MAPPING)), dataset_id="d")


def test_request_errors(tmp_path: Path) -> None:
    fid = upload(tmp_path, "s.csv", csv_bytes(sales_rows({"A": 3})))
    with pytest.raises(InvalidInput, match="no column"):
        ingest.validate_import(
            tmp_path, request((fid, "own_sales", {**SALES_MAPPING, "price": "Nope"}))
        )
    with pytest.raises(InvalidInput, match="has no column"):
        ingest.validate_import(tmp_path, request((fid, "own_sales", {"colour": "SKU"})))
    with pytest.raises(NotFound):
        ingest.validate_import(tmp_path, request(("up0123456789", "own_sales", SALES_MAPPING)))


def test_report_is_json_safe(tmp_path: Path) -> None:
    rows = sales_rows({"A": 40})
    rows[0]["Sale Price"] = "inf"
    report = validate(tmp_path, rows)
    payload = report.model_dump_json()
    assert "NaN" not in payload
    assert pd.notna(report.date_start)
