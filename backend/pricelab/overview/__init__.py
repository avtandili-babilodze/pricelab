"""Dataset summaries, overview statistics and product time series. Owner: track 3.

Modules: `stats.py` (KPIs, per-category and per-product statistics, with their definitions),
`series.py` (one product over time), `summary.py` (dataset summary and notices), `cache.py`
(reuse of results for the same in-memory dataset). The quality report reuses the import
validation rules (`pricelab.ingest.importer`).
"""

from __future__ import annotations

from pricelab.ingest.importer import dataset_quality_report
from pricelab.overview import series as _series
from pricelab.overview import stats as _stats
from pricelab.overview import summary as _summary
from pricelab.overview.cache import cached
from pricelab.retail_calendar import event_spans
from pricelab.schema import (
    AnalysisState,
    Dataset,
    DatasetOverview,
    DatasetSummary,
    ProductInfo,
    ProductSeries,
    ValidationReport,
)

__all__ = [
    "dataset_overview",
    "dataset_summary",
    "list_products",
    "product_series",
    "quality_report",
]


def dataset_summary(dataset: Dataset, analyses: list[AnalysisState]) -> DatasetSummary:
    """Headline facts about a dataset, plus the state of its analyses (passed in by the API)."""
    return _summary.dataset_summary(dataset, analyses)


def quality_report(dataset: Dataset) -> ValidationReport:
    """The data-quality report of an already-built dataset."""
    return cached(dataset, "quality", lambda: dataset_quality_report(dataset))


def dataset_overview(dataset: Dataset, summary: DatasetSummary) -> DatasetOverview:
    """KPIs, per-category statistics, the quality report and the events in range."""

    def compute() -> DatasetOverview:
        view = _stats.sales_view(dataset.own_sales, dataset.products)
        start, end = dataset.date_range
        calendar = dataset.calendar
        in_range = calendar[calendar["date"].between(start, end)] if len(calendar) else calendar
        return DatasetOverview(
            dataset=summary,
            kpis=_stats.kpis(dataset, view),
            by_category=_stats.category_stats(dataset, view),
            quality=quality_report(dataset),
            events=event_spans(in_range),
        )

    # The summary changes when analyses run; everything else is fixed for a given dataset.
    return cached(dataset, "overview", compute).model_copy(update={"dataset": summary})


def list_products(dataset: Dataset) -> list[ProductInfo]:
    """Every product with headline statistics, in the products table's order."""
    return cached(
        dataset,
        "products",
        lambda: _stats.product_infos(
            dataset, _stats.sales_view(dataset.own_sales, dataset.products)
        ),
    )


def product_series(dataset: Dataset, product_id: str) -> ProductSeries:
    """Our price, competitor prices, sales, stock and events for one product over time.

    Raises `pricelab.errors.NotFound` for an unknown product.
    """
    return _series.product_series(dataset, product_id)
