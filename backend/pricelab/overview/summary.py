"""Dataset summaries and the notices shown with them.

Notices are short messages for the user about the data as a whole:

- `simulated_data` (info): simulated results prove the method, not facts about a market;
- `no_competitor_data`, `no_stock_data`, `no_cost_data` (warning): a missing input switches a
  feature off (the same sentences as the import report's "degraded" list);
- `dataset_note` (info): each of the dataset's own notes (for a sample: where the data comes
  from and its limits; for an upload: the fixes applied at import).
"""

from __future__ import annotations

import pandas as pd

from pricelab.ingest.importer import NO_COMPETITORS, NO_COST, NO_STOCK
from pricelab.overview.stats import category_order
from pricelab.schema import AnalysisState, Capabilities, Dataset, DatasetSummary, Notice

SIMULATED = "Simulated data: results prove the method, not facts about a real market."


def notices(dataset: Dataset, capabilities: Capabilities) -> list[Notice]:
    out: list[Notice] = []
    if dataset.source == "simulated":
        out.append(Notice(level="info", code="simulated_data", message=SIMULATED))
    if not capabilities.has_competitors:
        out.append(Notice(level="warning", code="no_competitor_data", message=NO_COMPETITORS))
    if not capabilities.has_stock:
        out.append(Notice(level="warning", code="no_stock_data", message=NO_STOCK))
    if not capabilities.has_cost:
        out.append(Notice(level="warning", code="no_cost_data", message=NO_COST))
    out += [Notice(level="info", code="dataset_note", message=note) for note in dataset.notes]
    return out


def competitor_names(dataset: Dataset) -> list[str]:
    comp = dataset.competitor_prices
    if comp is None or comp.empty:
        return []
    return sorted(str(c) for c in pd.unique(comp["competitor"].astype("str")))


def dataset_summary(dataset: Dataset, analyses: list[AnalysisState]) -> DatasetSummary:
    sales = dataset.own_sales
    start, end = dataset.date_range
    capabilities = dataset.capabilities()
    sold = sales["product_id"].astype("str").unique()
    products = dataset.products
    sold_categories = set(
        products.loc[products["product_id"].astype("str").isin(sold), "category"].unique()
    )
    return DatasetSummary(
        id=dataset.id,
        name=dataset.name,
        source=dataset.source,
        created_at=dataset.created_at,
        frequency=dataset.frequency,
        start_date=start.date(),
        end_date=end.date(),
        n_periods=int(sales["date"].nunique()),
        n_products=len(sold),
        n_rows=len(sales),
        price_unit=dataset.price_unit,
        currency=dataset.currency if dataset.price_unit == "currency" else None,
        categories=[c for c in category_order(dataset) if c in sold_categories],
        competitors=competitor_names(dataset),
        capabilities=capabilities,
        analyses=analyses,
        notices=notices(dataset, capabilities),
    )
