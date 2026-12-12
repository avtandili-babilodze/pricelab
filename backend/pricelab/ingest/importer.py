"""The import pipeline: read -> map -> type -> clean -> check -> report -> Dataset.

`validate_import` and `build_dataset` run exactly the same pipeline (`prepare_import`), so the
report the user accepts describes precisely the fixes the dataset will contain.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pricelab.errors import InvalidInput, ValidationFailed
from pricelab.ingest.cleaning import (
    DEFAULT_CATEGORY,
    clean_calendar,
    clean_competitors,
    clean_own_sales,
    clean_products,
    default_products,
    type_table,
)
from pricelab.ingest.files import (
    detect_format,
    excel_sheets,
    read_excel_head,
    read_raw,
    upload_path,
)
from pricelab.ingest.issues import IssueLog
from pricelab.ingest.mapping import guess_mapping
from pricelab.ingest.timeline import check_time_structure
from pricelab.retail_calendar import build_calendar
from pricelab.schema import (
    TABLES,
    Capabilities,
    ColumnInfo,
    Dataset,
    Frequency,
    ImportFilePreview,
    ImportRequest,
    TableInfo,
    TableName,
    ValidationReport,
)
from pricelab.schema.imports import CellValue
from pricelab.text import count, listing, plural, verb

PREVIEW_ROWS = 20

NO_COMPETITORS = "No competitor data: competitor terms are dropped from the models."
NO_STOCK = (
    "No stock data: the stockout correction (M2) is skipped, so sales on sold-out days count as "
    "full demand."
)
NO_COST = "No cost data: profit and the best price need a unit cost entered by hand."
NO_PRODUCTS = "No products table: every product is in the category 'all'."
NO_CATEGORY = "The products table has no category column: every product is in the category 'all'."
NO_ORIGINAL_PRICE = (
    "No original (list) price: discounts cannot be told apart from price changes, so the "
    "discount depth is zero everywhere."
)
NO_DISCOUNTS = (
    "No row is discounted (the price equals the original price everywhere): discount effects "
    "cannot be estimated."
)
NO_CALENDAR = "No calendar uploaded: the built-in Georgian holiday and retail calendar is used."

TABLE_WORDS: dict[TableName, str] = {
    "own_sales": "own sales",
    "competitor_prices": "competitor prices",
    "products": "the products table",
    "calendar": "the calendar",
}
"""How each table is named inside a sentence."""


# --------------------------------------------------------------------------- schema and preview


def table_infos() -> list[TableInfo]:
    return [
        TableInfo(
            name=spec.name,
            required=spec.required,
            description=spec.description,
            columns=[
                ColumnInfo(name=c.name, kind=c.kind, required=c.required, description=c.description)
                for c in spec.columns
            ],
        )
        for spec in TABLES.values()
    ]


def json_cell(value: object) -> CellValue:
    """A raw cell as a JSON-safe value (NaN and infinity become None)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, pd.Timestamp | dt.datetime):
        stamp = pd.Timestamp(value)
        return stamp.date().isoformat() if stamp == stamp.normalize() else stamp.isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    return str(value)


SHEET_SCORE_ROWS = 50


def best_sheet(path: Path, table: TableName) -> str | None:
    """The sheet whose columns best match `table` (None for CSV or a one-sheet workbook).

    Score = sum of the guessed mapping's confidences for the required columns, computed on the
    first 50 rows of each sheet; ties go to the earlier sheet.
    """
    if detect_format(path) == "csv":
        return None
    sheets = excel_sheets(path, detect_format(path))
    if len(sheets) < 2:
        return None
    spec = TABLES[table]

    def score(sheet: str) -> float:
        head = read_excel_head(path, sheet, SHEET_SCORE_ROWS)
        return sum(m.confidence for m in guess_mapping(spec, head) if m.required)

    scores = [score(sheet) for sheet in sheets]
    return sheets[int(np.argmax(scores))]


def preview_upload(
    uploads_dir: Path, file_id: str, table: TableName, sheet: str | None = None
) -> ImportFilePreview:
    """Preview of a stored upload. Without a sheet, the best-matching sheet is read."""
    path = upload_path(uploads_dir, file_id)
    raw = read_raw(path, sheet if sheet is not None else best_sheet(path, table))
    frame = raw.frame
    head = frame.head(PREVIEW_ROWS)
    rows = [
        {str(col): json_cell(value) for col, value in zip(head.columns, record, strict=True)}
        for record in head.itertuples(index=False, name=None)
    ]
    return ImportFilePreview(
        file_id=file_id,
        filename=path.name,
        table=table,
        sheets=raw.sheets,
        sheet=raw.sheet,
        columns=[str(c) for c in frame.columns],
        n_rows=len(frame),
        preview_rows=rows,
        mapping=guess_mapping(TABLES[table], frame),
    )


# --------------------------------------------------------------------------- pipeline


@dataclass
class PreparedImport:
    """Cleaned tables plus everything the report needs."""

    tables: dict[TableName, pd.DataFrame]
    rows_read: dict[str, int]
    """Rows read from the files, per table (before any cleaning)."""
    mapped: dict[TableName, set[str]]
    """Target columns that were mapped and readable, per table."""
    sources: dict[TableName, list[str]]
    """File (and sheet) names per table, for the dataset notes."""
    log: IssueLog
    frequency: Frequency = "irregular"


def _checked_mapping(
    table: TableName, mapping: dict[str, str | None], columns: list[str]
) -> dict[str, str]:
    """The non-empty mapping entries; unknown targets or sources are request errors."""
    spec = TABLES[table]
    unknown_targets = sorted(set(mapping) - set(spec.column_names))
    if unknown_targets:
        n = len(unknown_targets)
        raise InvalidInput(
            f"The {table.replace('_', ' ')} table has no {plural('column', n)} "
            f"{listing(unknown_targets)}."
        )
    chosen = {target: source for target, source in mapping.items() if source}
    missing_sources = sorted({s for s in chosen.values() if s not in columns})
    if missing_sources:
        n = len(missing_sources)
        raise InvalidInput(
            f"The file has no {plural('column', n)} {listing(map(repr, missing_sources))}."
        )
    return chosen


def _read_tables(
    uploads_dir: Path, request: ImportRequest, log: IssueLog
) -> tuple[dict[TableName, list[pd.DataFrame]], PreparedImport]:
    frames: dict[TableName, list[pd.DataFrame]] = defaultdict(list)
    prepared = PreparedImport({}, defaultdict(int), defaultdict(set), defaultdict(list), log)
    for item in request.tables:
        spec = TABLES[item.table]
        path = upload_path(uploads_dir, item.file_id)
        # The same default sheet as the preview, so a request with sheet=null reads what the
        # user saw.
        raw = read_raw(path, item.sheet if item.sheet is not None else best_sheet(path, item.table))
        columns = [str(c) for c in raw.frame.columns]
        mapping = _checked_mapping(item.table, item.mapping, columns)
        prepared.rows_read[item.table] += len(raw.frame)
        label = path.name + (f" (sheet {raw.sheet})" if raw.sheet else "")
        prepared.sources[item.table].append(label)
        unmapped = [c for c in spec.required_columns if c not in mapping]
        if unmapped:
            log.add(
                "error",
                "unmapped_required",
                item.table,
                f"{label}: the required {plural('column', len(unmapped))} {listing(unmapped)} "
                f"{verb(len(unmapped), 'is')} not mapped.",
                count=len(unmapped),
                examples=unmapped,
            )
            continue
        mapped = pd.DataFrame({target: raw.frame[source] for target, source in mapping.items()})
        typed = type_table(spec, mapped, log)
        if typed is not None:
            frames[item.table].append(typed)
            prepared.mapped[item.table] |= set(typed.columns)
    return frames, prepared


def prepare_import(uploads_dir: Path, request: ImportRequest) -> PreparedImport:
    """Read, map, type and clean every uploaded table, logging each problem and fix."""
    log = IssueLog()
    frames, prepared = _read_tables(uploads_dir, request, log)
    if "own_sales" not in prepared.rows_read:
        log.add(
            "error",
            "unmapped_required",
            "own_sales",
            "No sales table: upload your own sales (date, product, units sold, price).",
        )
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}
    if "own_sales" not in tables:
        return prepared

    sales = clean_own_sales(tables["own_sales"], log)
    if sales["date"].nunique() < 2:
        log.add(
            "error",
            "too_little_data",
            "own_sales",
            f"After cleaning, the sales table has {count(len(sales), 'valid row')} on "
            f"{count(sales['date'].nunique(), 'date')}; at least two dates are needed.",
            count=len(sales),
        )
        return prepared
    prepared.tables["own_sales"] = sales
    prepared.frequency = check_time_structure(sales, log)
    sold = sorted(sales["product_id"].unique())
    if "competitor_prices" in tables:
        prepared.tables["competitor_prices"] = clean_competitors(
            tables["competitor_prices"], log, set(sold)
        )
    if "products" in tables:
        prepared.tables["products"] = clean_products(tables["products"], log, sold)
    if "calendar" in tables:
        prepared.tables["calendar"] = clean_calendar(tables["calendar"], log)
    return prepared


def _degraded(prepared: PreparedImport, capabilities: Capabilities) -> list[str]:
    out = []
    if not capabilities.has_competitors:
        out.append(NO_COMPETITORS)
    if not capabilities.has_stock:
        out.append(NO_STOCK)
    if not capabilities.has_cost:
        out.append(NO_COST)
    sales = prepared.tables["own_sales"]
    if "original_price" not in prepared.mapped.get("own_sales", set()):
        out.append(NO_ORIGINAL_PRICE)
    elif not (sales["price"] < sales["original_price"]).any():
        out.append(NO_DISCOUNTS)
    if "products" not in prepared.rows_read:
        out.append(NO_PRODUCTS)
    elif "category" not in prepared.mapped.get("products", set()):
        out.append(NO_CATEGORY)
    if "calendar" not in prepared.rows_read:
        out.append(NO_CALENDAR)
    return out


def _dates_in_ns(frame: pd.DataFrame) -> pd.DataFrame:
    """The schema's date convention: datetime64[ns] at midnight."""
    return frame.assign(date=frame["date"].astype("datetime64[ns]").dt.normalize())


def assemble_dataset(
    prepared: PreparedImport,
    *,
    dataset_id: str,
    name: str,
    created_at: dt.datetime,
    currency: str | None = None,
) -> Dataset:
    """A `Dataset` from cleaned tables, filling every default.

    - original_price = price where it is missing (no discount information);
    - no products table: every product in category 'all', named by its id;
    - no calendar: the built-in Georgian calendar over the sales' date range;
    - stockout derived from stock_on_hand when no flag was given (done by the cleaning step).
    """
    sales = prepared.tables["own_sales"].copy()
    if "original_price" not in sales.columns:
        sales["original_price"] = sales["price"]
    sales["product_id"] = sales["product_id"].astype("str")
    order = [c for c in TABLES["own_sales"].column_names if c in sales.columns]
    sales = sales[order]
    sold = sorted(sales["product_id"].unique())
    products = prepared.tables.get("products")
    if products is None:
        products = default_products(sold)
    calendar = prepared.tables.get("calendar")
    if calendar is None:
        start, end = sales["date"].min().date(), sales["date"].max().date()
        calendar = build_calendar(start, end)
    competitors = prepared.tables.get("competitor_prices")
    if competitors is not None and competitors.empty:
        competitors = None
    sales, calendar = _dates_in_ns(sales), _dates_in_ns(calendar)
    competitors = _dates_in_ns(competitors) if competitors is not None else None
    notes = [
        f"Imported {TABLE_WORDS[table]} from {listing(files)}."
        for table, files in prepared.sources.items()
    ]
    notes += [issue.message for issue in prepared.log.warnings()]
    dataset = Dataset(
        id=dataset_id,
        name=name,
        source="upload",
        created_at=created_at,
        own_sales=sales,
        products=products,
        calendar=calendar,
        competitor_prices=competitors,
        frequency=prepared.frequency,
        notes=notes,
        currency=currency,
    )
    dataset.check()
    return dataset


def _report(
    prepared: PreparedImport, capabilities: Capabilities, degraded: list[str]
) -> ValidationReport:
    sales = prepared.tables.get("own_sales")
    has_dates = sales is not None and not sales.empty
    return ValidationReport(
        ok=not prepared.log.has_errors,
        frequency=prepared.frequency,
        n_rows=dict(prepared.rows_read),
        date_start=sales["date"].min().date() if has_dates else None,
        date_end=sales["date"].max().date() if has_dates else None,
        n_products=int(sales["product_id"].nunique()) if sales is not None else 0,
        issues=prepared.log.issues,
        capabilities=capabilities,
        degraded=degraded,
    )


def _no_capabilities() -> Capabilities:
    return Capabilities(
        has_competitors=False, has_stock=False, has_cost=False, has_truth=False, has_events=False
    )


def validate_import(uploads_dir: Path, request: ImportRequest) -> ValidationReport:
    prepared = prepare_import(uploads_dir, request)
    if "own_sales" not in prepared.tables:
        return _report(prepared, _no_capabilities(), [])
    dataset = assemble_dataset(
        prepared, dataset_id="preview", name=request.name, created_at=dt.datetime.now(dt.UTC)
    )
    capabilities = dataset.capabilities()
    return _report(prepared, capabilities, _degraded(prepared, capabilities))


def build_dataset(uploads_dir: Path, request: ImportRequest, *, dataset_id: str) -> Dataset:
    prepared = prepare_import(uploads_dir, request)
    errors = prepared.log.errors()
    if errors or "own_sales" not in prepared.tables:
        listed = " ".join(f"{TABLE_WORDS[e.table].capitalize()}: {e.message}" for e in errors)
        raise ValidationFailed(f"The data cannot be imported: {listed}".strip())
    return assemble_dataset(
        prepared,
        dataset_id=dataset_id,
        name=request.name,
        created_at=dt.datetime.now(dt.UTC),
        currency=request.currency,
    )


# --------------------------------------------------------------------------- existing datasets


def dataset_quality_report(dataset: Dataset) -> ValidationReport:
    """The quality report of a dataset that is already built (simulated, sample or imported).

    The cleaning rules run on copies of the tables: on a built dataset they normally find
    nothing to fix, so what remains are the descriptive checks (gaps, short histories,
    frequency). Fixes applied at import time are listed in the dataset's notes.
    """
    log = IssueLog()
    sales = clean_own_sales(dataset.own_sales, log)
    sold = sorted(sales["product_id"].unique())
    if dataset.competitor_prices is not None and len(dataset.competitor_prices):
        clean_competitors(dataset.competitor_prices, log, set(sold))
    clean_products(dataset.products, log, sold)
    if len(sales) and sales["date"].nunique() >= 2:
        check_time_structure(sales, log)
    capabilities = dataset.capabilities()
    degraded = []
    if not capabilities.has_competitors:
        degraded.append(NO_COMPETITORS)
    if not capabilities.has_stock:
        degraded.append(NO_STOCK)
    if not capabilities.has_cost:
        degraded.append(NO_COST)
    if set(dataset.products["category"].astype(str).unique()) == {DEFAULT_CATEGORY}:
        degraded.append("Every product is in the category 'all' (no product categories).")
    n_rows = {"own_sales": len(dataset.own_sales)}
    if dataset.competitor_prices is not None:
        n_rows["competitor_prices"] = len(dataset.competitor_prices)
    n_rows |= {"products": len(dataset.products), "calendar": len(dataset.calendar)}
    start, end = dataset.date_range
    return ValidationReport(
        ok=not log.has_errors,
        frequency=dataset.frequency,
        n_rows=n_rows,
        date_start=start.date() if pd.notna(start) else None,
        date_end=end.date() if pd.notna(end) else None,
        n_products=int(dataset.own_sales["product_id"].nunique()),
        issues=log.issues,
        capabilities=capabilities,
        degraded=degraded,
    )
