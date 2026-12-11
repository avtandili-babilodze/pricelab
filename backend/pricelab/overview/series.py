"""One product over time: our price, competitor prices, sales, stock, events (and true demand).

This backs the interactive price-history chart, so it touches only the rows of one product:
a boolean mask over own_sales (146,000 rows) and competitor_prices (584,000 rows) is a few
milliseconds; every other step works on that product's ~730 rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricelab.errors import NotFound
from pricelab.overview.stats import finite_or_none, product_infos, sales_view, stockout_flags
from pricelab.retail_calendar import event_spans
from pricelab.schema import (
    CompetitorPoint,
    CompetitorSeries,
    Dataset,
    ProductSeries,
    SeriesPoint,
)


def _optional_column(frame: pd.DataFrame, column: str) -> list[float | None]:
    if column not in frame.columns:
        return [None] * len(frame)
    return [finite_or_none(v) for v in frame[column].astype(float)]


def _true_demand(dataset: Dataset, product_id: str, dates: pd.Series) -> list[float | None]:
    """Simulated data only: realised demand before the stock cap, aligned to `dates`."""
    truth = dataset.true_demand
    if truth is None or "demand" not in truth.columns:
        return [None] * len(dates)
    mine = truth[truth["product_id"].astype("str") == product_id]
    lookup = pd.Series(mine["demand"].astype(float).to_numpy(), index=mine["date"].to_numpy())
    lookup = lookup[~lookup.index.duplicated()]
    return [finite_or_none(v) for v in lookup.reindex(dates.to_numpy()).to_numpy()]


def _competitor_series(dataset: Dataset, product_id: str) -> list[CompetitorSeries]:
    comp = dataset.competitor_prices
    if comp is None or comp.empty:
        return []
    mine = comp[comp["product_id"].astype("str") == product_id].sort_values(["competitor", "date"])
    if mine.empty:
        return []
    price = mine["price"].astype(float)
    original = (
        mine["original_price"].astype(float).fillna(price)
        if "original_price" in mine.columns
        else price
    )
    in_stock = (
        mine["in_stock"].fillna(True).astype(bool)
        if "in_stock" in mine.columns
        else pd.Series(True, index=mine.index)
    )
    frame = pd.DataFrame(
        {
            "competitor": mine["competitor"].astype("str"),
            "date": mine["date"].dt.date,
            "price": price,
            "original_price": np.maximum(original, price),
            "in_stock": in_stock,
        }
    )
    out = []
    for competitor, rows in frame.groupby("competitor", sort=True):
        points = [
            CompetitorPoint(date=d, price=p, original_price=o, in_stock=s)
            for d, p, o, s in zip(
                rows["date"], rows["price"], rows["original_price"], rows["in_stock"], strict=True
            )
            if np.isfinite(p) and np.isfinite(o)
        ]
        out.append(CompetitorSeries(competitor=str(competitor), points=points))
    return out


def product_series(dataset: Dataset, product_id: str) -> ProductSeries:
    """Our price, competitor prices, sales, stock and events for one product over time."""
    sales = dataset.own_sales
    mask = sales["product_id"].astype("str") == product_id
    if not mask.any():
        raise NotFound(f"No product {product_id!r} in dataset {dataset.id!r}.")
    rows = sales[mask].sort_values("date")
    view = sales_view(rows, dataset.products)
    flags = stockout_flags(rows)
    is_stockout = flags.to_numpy() if flags is not None else np.zeros(len(rows), dtype=bool)
    points = [
        SeriesPoint(
            date=day,
            price=price,
            original_price=original,
            discount_depth=depth,
            units_sold=units,
            stock_on_hand=stock,
            is_stockout=bool(out),
            true_demand=truth,
        )
        for day, price, original, depth, units, stock, out, truth in zip(
            view["date"].dt.date,
            view["price"],
            view["original_price"],
            view["depth"],
            view["units"],
            _optional_column(rows, "stock_on_hand"),
            is_stockout,
            _true_demand(dataset, product_id, rows["date"]),
            strict=True,
        )
    ]
    first, last = rows["date"].iloc[0], rows["date"].iloc[-1]
    calendar = dataset.calendar
    in_range = calendar[calendar["date"].between(first, last)] if len(calendar) else calendar
    return ProductSeries(
        product=product_infos(dataset, view)[0],
        points=points,
        competitors=_competitor_series(dataset, product_id),
        events=event_spans(in_range),
    )
