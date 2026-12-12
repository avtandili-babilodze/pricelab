"""The four input tables (PLAN section 5.1) and the in-memory `Dataset` that holds them.

These are *dataframe* schemas, not row-by-row pydantic models: real uploads have millions of rows,
so each table is a pandas DataFrame whose columns follow a `TableSpec`. `Dataset.check()` verifies
the structure (columns present, correct kinds); the data-quality report (negative prices,
duplicates, gaps, ...) is built by the `ingest` package.

Conventions every package relies on:

- one row per (date, product_id) in `own_sales`, and per (date, competitor, product_id) in
  `competitor_prices`;
- `date` columns are datetime64 at midnight (any unit; importers emit `[ns]`, the simulator
  `[s]`); string columns use pandas' string dtype;
- prices are in one currency (GEL in the simulator);
- `stock_on_hand` is the stock available at the *start* of the period, before that period's sales.
  A period is a *stockout* when sales were limited by stock (`units_sold >= stock_on_hand`); a
  source that only knows "it sold out" can provide the `stockout` flag directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal

import pandas as pd
from pydantic import Field

from pricelab.schema.common import ApiModel, DataSource, Frequency, PriceUnit, TableName

if TYPE_CHECKING:
    from pricelab.schema.simulation import SimulationTruth

ColumnKind = Literal["date", "string", "float", "bool"]


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: ColumnKind
    required: bool
    description: str
    synonyms: tuple[str, ...] = ()
    """Other names this column often has in real files; a hint for automatic column mapping."""


@dataclass(frozen=True)
class TableSpec:
    name: TableName
    required: bool
    description: str
    key: tuple[str, ...]
    columns: tuple[ColumnSpec, ...]

    def column(self, name: str) -> ColumnSpec:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(f"{self.name} has no column {name!r}")

    @property
    def required_columns(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.required)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)


OWN_SALES = TableSpec(
    name="own_sales",
    required=True,
    description="Our own sales: one row per product per period (day or week).",
    key=("date", "product_id"),
    columns=(
        ColumnSpec(
            "date", "date", True, "Day (or week start).", ("day", "week", "sale_date", "dt")
        ),
        ColumnSpec(
            "product_id",
            "string",
            True,
            "Product identifier.",
            ("sku", "item", "item_id", "product", "article"),
        ),
        ColumnSpec(
            "units_sold",
            "float",
            True,
            "Units sold in the period (>= 0).",
            ("units", "sales", "qty", "quantity", "sale_amount", "sold"),
        ),
        ColumnSpec(
            "price",
            "float",
            True,
            "Actual selling price per unit (> 0).",
            ("sale_price", "selling_price", "unit_price", "net_price"),
        ),
        ColumnSpec(
            "original_price",
            "float",
            False,
            "List price before discount (>= price). If missing, assumed equal to price, "
            "so there is no discount information.",
            ("list_price", "regular_price", "base_price", "old_price", "rrp", "msrp"),
        ),
        ColumnSpec(
            "stock_on_hand",
            "float",
            False,
            "Units in stock at the start of the period.",
            ("stock", "inventory", "on_hand", "stock_level"),
        ),
        ColumnSpec(
            "cost",
            "float",
            False,
            "Unit purchase cost on that date (used for profit and as a price instrument).",
            ("unit_cost", "purchase_price", "cogs", "buy_price"),
        ),
        ColumnSpec(
            "stockout",
            "bool",
            False,
            "True when sales were limited by stock in that period "
            "(derived from stock_on_hand when absent).",
            ("out_of_stock", "sold_out", "oos"),
        ),
    ),
)

COMPETITOR_PRICES = TableSpec(
    name="competitor_prices",
    required=False,
    description="Competitor prices, as a price-tracking service collects them: "
    "one row per competitor, product and period.",
    key=("date", "competitor", "product_id"),
    columns=(
        ColumnSpec(
            "date", "date", True, "Day (or week start).", ("day", "week", "dt", "scraped_at")
        ),
        ColumnSpec(
            "competitor",
            "string",
            True,
            "Competitor name.",
            ("shop", "store", "retailer", "seller", "site"),
        ),
        ColumnSpec(
            "product_id",
            "string",
            True,
            "Our product identifier that this competitor product matches.",
            ("sku", "item", "item_id", "product"),
        ),
        ColumnSpec(
            "price",
            "float",
            True,
            "Competitor's selling price.",
            ("sale_price", "current_price", "competitor_price"),
        ),
        ColumnSpec(
            "original_price",
            "float",
            False,
            "Competitor's list price before discount.",
            ("list_price", "regular_price", "old_price"),
        ),
        ColumnSpec(
            "in_stock",
            "bool",
            False,
            "Whether the competitor had the product in stock (assumed true if missing).",
            ("available", "availability", "instock", "stock_status"),
        ),
    ),
)

PRODUCTS = TableSpec(
    name="products",
    required=False,
    description="Product catalogue. Without it, every product gets the category 'all'.",
    key=("product_id",),
    columns=(
        ColumnSpec(
            "product_id",
            "string",
            True,
            "Product identifier.",
            ("sku", "item", "item_id", "product"),
        ),
        ColumnSpec(
            "category",
            "string",
            False,
            "Product category (defaults to 'all').",
            ("cat", "category_name", "group", "department", "first_category_id"),
        ),
        ColumnSpec("brand", "string", False, "Brand.", ("make", "manufacturer", "vendor")),
        ColumnSpec(
            "name",
            "string",
            False,
            "Product name (defaults to the product_id).",
            ("title", "description", "product_name", "item_name"),
        ),
        ColumnSpec(
            "unit_cost",
            "float",
            False,
            "Typical unit cost (used for profit when own_sales has no cost).",
            ("cost", "purchase_price", "cogs"),
        ),
    ),
)

CALENDAR = TableSpec(
    name="calendar",
    required=False,
    description="Holidays and retail events. If absent, the built-in Georgian calendar is used.",
    key=("date", "event"),
    columns=(
        ColumnSpec(
            "date", "date", True, "Date of the event (one row per day it covers).", ("day", "dt")
        ),
        ColumnSpec(
            "event",
            "string",
            True,
            "Event key, e.g. 'new_year', 'black_friday'.",
            ("holiday", "event_name", "name"),
        ),
        ColumnSpec(
            "kind",
            "string",
            False,
            "'holiday' (public holiday) or 'retail' (shopping event).",
            ("type",),
        ),
    ),
)

TABLES: dict[TableName, TableSpec] = {
    spec.name: spec for spec in (OWN_SALES, COMPETITOR_PRICES, PRODUCTS, CALENDAR)
}


class SchemaError(ValueError):
    """A table does not follow its `TableSpec` (missing column or wrong kind)."""


class Capabilities(ApiModel):
    """Which optional inputs a dataset has. Missing inputs switch features off; the UI says so."""

    has_competitors: bool = Field(description="Competitor prices are available.")
    has_stock: bool = Field(description="Stock levels or stockout flags are available.")
    has_cost: bool = Field(description="Unit costs are available (profit, best price, instrument).")
    has_truth: bool = Field(description="Simulated data with known true parameters.")
    has_events: bool = Field(description="At least one calendar event falls in the data range.")


def _kind_matches(series: pd.Series, kind: ColumnKind) -> bool:
    if kind == "date":
        return pd.api.types.is_datetime64_any_dtype(series)
    if kind == "string":
        return pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)
    if kind == "float":
        return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    return pd.api.types.is_bool_dtype(series)


def check_table(spec: TableSpec, frame: pd.DataFrame) -> list[str]:
    """Return a list of structural problems (empty when the table follows the spec)."""
    problems = [
        f"{spec.name}: missing required column {name!r}"
        for name in spec.required_columns
        if name not in frame.columns
    ]
    for col in spec.columns:
        if col.name in frame.columns and not _kind_matches(frame[col.name], col.kind):
            problems.append(
                f"{spec.name}.{col.name}: expected {col.kind}, got dtype {frame[col.name].dtype}"
            )
    return problems


@dataclass
class Dataset:
    """Everything the models need about one data source, in memory.

    `own_sales` and `products` are always present (the importer creates a one-category product
    table when none was uploaded). `calendar` is always present (the built-in Georgian calendar
    when none was uploaded), but may be empty. `competitor_prices` is `None` when there is no
    competitor data. `truth` and `true_demand` exist only for simulated data.
    """

    id: str
    name: str
    source: DataSource
    created_at: datetime
    own_sales: pd.DataFrame
    products: pd.DataFrame
    calendar: pd.DataFrame
    competitor_prices: pd.DataFrame | None = None
    frequency: Frequency = "daily"
    truth: SimulationTruth | None = None
    true_demand: pd.DataFrame | None = None
    """Simulated data only: columns `date, product_id, expected_demand, demand`: the mean λ and
    the realised demand *before* stock capped it (sales = min(demand, stock))."""
    notes: list[str] = field(default_factory=list)
    """Plain-English remarks about the data (shown on the Overview page)."""
    price_unit: PriceUnit = "currency"
    """What the price, list price, competitor price and cost columns are measured in."""
    currency: str | None = None
    """ISO 4217 code of the prices when `price_unit` is "currency" and the currency is known."""

    def check(self) -> None:
        """Raise `SchemaError` if any table breaks its spec."""
        frames: dict[TableName, pd.DataFrame | None] = {
            "own_sales": self.own_sales,
            "products": self.products,
            "calendar": self.calendar,
            "competitor_prices": self.competitor_prices,
        }
        problems: list[str] = []
        for table, frame in frames.items():
            if frame is not None:
                problems.extend(check_table(TABLES[table], frame))
        if problems:
            raise SchemaError("; ".join(problems))

    @property
    def date_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        dates = self.own_sales["date"]
        return dates.min(), dates.max()

    def capabilities(self) -> Capabilities:
        sales = self.own_sales
        has_stock = any(
            col in sales.columns and sales[col].notna().any()
            for col in ("stock_on_hand", "stockout")
        )
        has_cost = ("cost" in sales.columns and sales["cost"].notna().any()) or (
            "unit_cost" in self.products.columns and self.products["unit_cost"].notna().any()
        )
        start, end = self.date_range
        in_range = self.calendar["date"].between(start, end) if len(self.calendar) else []
        return Capabilities(
            has_competitors=self.competitor_prices is not None and len(self.competitor_prices) > 0,
            has_stock=bool(has_stock),
            has_cost=bool(has_cost),
            has_truth=self.truth is not None,
            has_events=bool(len(self.calendar) and in_range.any()),
        )
