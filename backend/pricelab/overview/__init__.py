"""Dataset summaries, overview statistics and product time series. Owner: track 3."""

from __future__ import annotations

from pricelab.schema import (
    AnalysisState,
    Dataset,
    DatasetOverview,
    DatasetSummary,
    ProductInfo,
    ProductSeries,
    ValidationReport,
)


def dataset_summary(dataset: Dataset, analyses: list[AnalysisState]) -> DatasetSummary:
    """Headline facts about a dataset, plus the state of its analyses (passed in by the API)."""
    raise NotImplementedError("track 3")


def quality_report(dataset: Dataset) -> ValidationReport:
    """The data-quality report of an already-built dataset."""
    raise NotImplementedError("track 3")


def dataset_overview(dataset: Dataset, summary: DatasetSummary) -> DatasetOverview:
    """KPIs, per-category statistics, the quality report and the events in range."""
    raise NotImplementedError("track 3")


def list_products(dataset: Dataset) -> list[ProductInfo]:
    raise NotImplementedError("track 3")


def product_series(dataset: Dataset, product_id: str) -> ProductSeries:
    """Our price, competitor prices, sales, stock and events for one product over time.

    Raises `pricelab.errors.NotFound` for an unknown product.
    """
    raise NotImplementedError("track 3")
