"""Datasets, their overview statistics, products and per-product time series."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field

from pricelab.schema.common import ApiModel, DataSource, Frequency, Notice, PriceUnit
from pricelab.schema.imports import ValidationReport
from pricelab.schema.tables import Capabilities

AnalysisKind = Literal["drivers", "accuracy", "competitor_forecast", "validation"]


class AnalysisState(ApiModel):
    kind: AnalysisKind
    status: Literal["not_run", "running", "ready", "failed"]
    job_id: str | None = None
    updated_at: datetime | None = None
    error: str | None = None


class DatasetSummary(ApiModel):
    id: str
    name: str
    source: DataSource
    created_at: datetime
    frequency: Frequency
    start_date: date
    end_date: date
    n_periods: int = Field(description="Number of distinct dates.")
    n_products: int
    n_rows: int = Field(description="Rows in own_sales.")
    price_unit: PriceUnit = Field(
        description="What prices and costs are measured in: money, or a share of the list price."
    )
    currency: str | None = Field(
        description="ISO 4217 code of the prices (e.g. 'GEL') when they are money and the "
        "currency is known; null otherwise."
    )
    categories: list[str]
    competitors: list[str]
    capabilities: Capabilities
    analyses: list[AnalysisState]
    notices: list[Notice] = Field(default_factory=list)


class CalendarEvent(ApiModel):
    """A holiday or retail event as a date span (one span per occurrence)."""

    event: str = Field(description="Event key, e.g. 'new_year'.")
    label: str = Field(description="Display name, e.g. 'New Year'.")
    kind: Literal["holiday", "retail"]
    start: date
    end: date


class OverviewKpis(ApiModel):
    total_units: float
    total_revenue: float
    discount_frequency: float = Field(description="Share of product-periods with a discount.")
    mean_discount_depth: float = Field(description="Mean depth 1 - price/original when discounted.")
    stockout_rate: float | None = Field(description="Share of product-periods that sold out.")
    competitor_out_of_stock_rate: float | None = None
    mean_gap_to_cheapest_competitor: float | None = Field(
        None, description="Mean of log(our price / cheapest in-stock competitor price)."
    )


class CategoryStats(ApiModel):
    category: str
    n_products: int
    mean_price: float
    mean_units_per_period: float
    discount_frequency: float
    mean_discount_depth: float
    stockout_rate: float | None


class DatasetOverview(ApiModel):
    dataset: DatasetSummary
    kpis: OverviewKpis
    by_category: list[CategoryStats]
    quality: ValidationReport
    events: list[CalendarEvent]


class ProductInfo(ApiModel):
    product_id: str
    name: str
    category: str
    brand: str | None
    unit_cost: float | None
    n_periods: int
    mean_price: float
    mean_units: float
    discount_frequency: float
    stockout_rate: float | None


class SeriesPoint(ApiModel):
    date: date
    price: float
    original_price: float
    discount_depth: float = Field(description="1 - price/original_price (0 when not discounted).")
    units_sold: float
    stock_on_hand: float | None
    is_stockout: bool
    true_demand: float | None = Field(
        None, description="Simulated data only: demand before the stock cap."
    )


class CompetitorPoint(ApiModel):
    date: date
    price: float
    original_price: float
    in_stock: bool


class CompetitorSeries(ApiModel):
    competitor: str
    points: list[CompetitorPoint]


class ProductSeries(ApiModel):
    product: ProductInfo
    points: list[SeriesPoint]
    competitors: list[CompetitorSeries]
    events: list[CalendarEvent]
