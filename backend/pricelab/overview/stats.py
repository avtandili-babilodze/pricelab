"""Descriptive statistics behind the Overview page: KPIs, per-category and per-product figures.

Definitions (one "product-period" is one row of `own_sales`):

- discount depth    d = 1 - price / original_price (0 when not discounted);
- discounted        d >= DISCOUNT_THRESHOLD (0.5%), so rounding noise in prices is not a discount;
- discount frequency = share of product-periods that are discounted;
- mean discount depth = mean of d over the discounted product-periods only (0 if none);
- stockout rate     = share of product-periods flagged as stockout (None without stock data);
- competitor out-of-stock rate = share of competitor rows with in_stock = False;
- mean gap to the cheapest competitor = mean over product-periods with competitor data of
  log(our price / cheapest in-stock competitor price), using the shared definition in
  `models.demand.competitor_summary`. Positive means we are more expensive;
- unit cost        = a product's latest known cost, the figure what-if and best price use
  (see `unit_costs`).

All computations are vectorised groupbys, so the page stays fast on 146,000-row datasets.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from pricelab.models.demand import competitor_summary
from pricelab.schema import CategoryStats, Dataset, OverviewKpis, ProductInfo

DISCOUNT_THRESHOLD = 0.005


def finite(value: object, default: float = 0.0) -> float:
    """A float that JSON can carry: NaN and infinity become `default`."""
    number = float(value)  # type: ignore[arg-type]
    return number if math.isfinite(number) else default


def finite_or_none(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)  # type: ignore[arg-type]
    return number if math.isfinite(number) else None


def stockout_flags(sales: pd.DataFrame) -> pd.Series | None:
    """Per-row stockout flag: the given flag, else units_sold >= opening stock; None if unknown."""
    if "stockout" in sales.columns and sales["stockout"].notna().any():
        return sales["stockout"].fillna(False).astype(bool)
    if "stock_on_hand" in sales.columns and sales["stock_on_hand"].notna().any():
        stock = sales["stock_on_hand"].astype(float)
        return stock.notna() & (sales["units_sold"].astype(float) >= stock)
    return None


def sales_view(sales: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """A lean per-row frame: ids, prices, units, discount depth, stockout flag and category."""
    price = sales["price"].astype(float)
    original = (
        sales["original_price"].astype(float).fillna(price)
        if "original_price" in sales.columns
        else price
    )
    depth = (1.0 - price / original).clip(lower=0.0)
    view = pd.DataFrame(
        {
            "date": sales["date"],
            "product_id": sales["product_id"].astype("str"),
            "price": price,
            "original_price": original,
            "units": sales["units_sold"].astype(float),
            "depth": depth,
            "discounted": depth >= DISCOUNT_THRESHOLD,
        }
    )
    view["revenue"] = view["price"] * view["units"]
    flags = stockout_flags(sales)
    view["stockout"] = flags.to_numpy() if flags is not None else np.nan
    categories = products.drop_duplicates("product_id").set_index("product_id")["category"]
    categories.index = categories.index.astype("str")
    view["category"] = view["product_id"].map(categories).fillna("all").astype("str")
    return view


def _mean_depth_when_discounted(view: pd.DataFrame, by: str | None) -> pd.Series | float:
    discounted_depth = view["depth"].where(view["discounted"])
    if by is None:
        return finite(discounted_depth.mean())
    return discounted_depth.groupby(view[by], sort=False).mean().fillna(0.0)


def kpis(dataset: Dataset, view: pd.DataFrame) -> OverviewKpis:
    has_stock = view["stockout"].notna().any()
    comp = dataset.competitor_prices
    comp_oos_rate: float | None = None
    gap: float | None = None
    if comp is not None and len(comp):
        in_stock = comp["in_stock"].astype(bool) if "in_stock" in comp.columns else None
        comp_oos_rate = 0.0 if in_stock is None else finite(1.0 - in_stock.mean())
        gap = _mean_gap_to_cheapest(comp, view)
    return OverviewKpis(
        total_units=finite(view["units"].sum()),
        total_revenue=finite(view["revenue"].sum()),
        discount_frequency=finite(view["discounted"].mean()),
        mean_discount_depth=float(_mean_depth_when_discounted(view, None)),
        stockout_rate=finite(view["stockout"].astype(float).mean()) if has_stock else None,
        competitor_out_of_stock_rate=comp_oos_rate,
        mean_gap_to_cheapest_competitor=gap,
    )


def _mean_gap_to_cheapest(competitors: pd.DataFrame, view: pd.DataFrame) -> float | None:
    summary = competitor_summary(competitors)
    summary["product_id"] = summary["product_id"].astype("str")
    merged = view[["date", "product_id", "price"]].merge(
        summary[["date", "product_id", "competitor_price"]], on=["date", "product_id"], how="inner"
    )
    merged = merged[merged["competitor_price"] > 0]
    if merged.empty:
        return None
    return finite_or_none(np.log(merged["price"] / merged["competitor_price"]).mean())


def category_order(dataset: Dataset) -> list[str]:
    """Categories in the order the products table lists them (the simulator's config order)."""
    return [str(c) for c in pd.unique(dataset.products["category"].astype("str"))]


def category_stats(dataset: Dataset, view: pd.DataFrame) -> list[CategoryStats]:
    has_stock = view["stockout"].notna().any()
    grouped = view.groupby("category", sort=False)
    table = grouped.agg(
        n_products=("product_id", "nunique"),
        mean_price=("price", "mean"),
        mean_units=("units", "mean"),
        discount_frequency=("discounted", "mean"),
    )
    table["mean_discount_depth"] = _mean_depth_when_discounted(view, "category")
    if has_stock:
        table["stockout_rate"] = view["stockout"].astype(float).groupby(view["category"]).mean()
    order = [c for c in category_order(dataset) if c in table.index]
    order += [c for c in table.index if c not in order]
    return [
        CategoryStats(
            category=str(category),
            n_products=int(table.at[category, "n_products"]),
            mean_price=finite(table.at[category, "mean_price"]),
            mean_units_per_period=finite(table.at[category, "mean_units"]),
            discount_frequency=finite(table.at[category, "discount_frequency"]),
            mean_discount_depth=finite(table.at[category, "mean_discount_depth"]),
            stockout_rate=finite(table.at[category, "stockout_rate"]) if has_stock else None,
        )
        for category in order
    ]


def unit_costs(dataset: Dataset) -> pd.Series:
    """Unit cost per product (index: product_id as str): its latest known cost.

    This is the cost what-if and best price use, so a product shows one cost everywhere. Each
    sales row's cost is `own_sales.cost`, or the products table's `unit_cost` where the row has
    none (the rule of `models.demand.scenario_from_history`); a product's unit cost is the cost
    on its latest row that has one. A product without sales rows keeps the table's cost.
    """
    sales = dataset.own_sales
    product_id = sales["product_id"].astype("str")
    cost = (
        sales["cost"].astype(float)
        if "cost" in sales.columns
        else pd.Series(np.nan, index=sales.index, dtype=float)
    )
    table_cost = pd.Series(np.nan, index=pd.Index([], dtype="str"), dtype=float)
    products = dataset.products
    if "unit_cost" in products.columns:
        table_cost = products.set_index(products["product_id"].astype("str"))["unit_cost"]
        table_cost = table_cost[~table_cost.index.duplicated()].astype(float)
        cost = cost.fillna(product_id.map(table_cost))
    rows = pd.DataFrame(
        {"date": sales["date"].to_numpy(), "product_id": product_id, "cost": cost.to_numpy()}
    ).dropna(subset=["cost"])
    latest = rows.sort_values("date", kind="stable").groupby("product_id", sort=False)["cost"]
    return latest.last().combine_first(table_cost.dropna())


def product_infos(dataset: Dataset, view: pd.DataFrame) -> list[ProductInfo]:
    """Headline statistics of every product in `view`, in the products table's order."""
    if view.empty:
        return []
    has_stock = view["stockout"].notna().any()
    grouped = view.groupby("product_id", sort=False)
    table = grouped.agg(
        n_periods=("date", "nunique"),
        mean_price=("price", "mean"),
        mean_units=("units", "mean"),
        discount_frequency=("discounted", "mean"),
    )
    if has_stock:
        table["stockout_rate"] = view["stockout"].astype(float).groupby(view["product_id"]).mean()
    products = dataset.products.drop_duplicates("product_id")
    products = products.set_index(products["product_id"].astype("str"))
    known = [p for p in products.index if p in table.index]
    order = pd.Index(known + [p for p in table.index if p not in products.index])
    table = table.reindex(order)
    names = _texts(products, "name", order)
    categories = _texts(products, "category", order)
    brands = _texts(products, "brand", order)
    costs = unit_costs(dataset).reindex(order)
    stockout = table["stockout_rate"] if has_stock else pd.Series(np.nan, index=order)
    rows = pd.DataFrame(
        {
            "product_id": [str(p) for p in order],
            # object dtype keeps None as None (a pandas string column would turn it into NaN)
            "name": pd.Series(names, dtype=object),
            "category": pd.Series(categories, dtype=object),
            "brand": pd.Series(brands, dtype=object),
            "unit_cost": costs.to_numpy(),
            "n_periods": table["n_periods"].to_numpy(),
            "mean_price": table["mean_price"].to_numpy(),
            "mean_units": table["mean_units"].to_numpy(),
            "discount_frequency": table["discount_frequency"].to_numpy(),
            "stockout_rate": stockout.to_numpy(),
        }
    )
    return [
        ProductInfo(
            product_id=row.product_id,
            name=row.name or row.product_id,
            category=row.category or "all",
            brand=row.brand,
            unit_cost=finite_or_none(row.unit_cost),
            n_periods=int(row.n_periods),
            mean_price=finite(row.mean_price),
            mean_units=finite(row.mean_units),
            discount_frequency=finite(row.discount_frequency),
            stockout_rate=finite(row.stockout_rate) if has_stock else None,
        )
        for row in rows.itertuples(index=False)  # one per product, not per sales row
    ]


def _texts(products: pd.DataFrame, column: str, order: pd.Index) -> list[str | None]:
    """A text column of the products table in `order`; blanks and absent values are None."""
    if column not in products.columns:
        return [None] * len(order)
    values = products[column].reindex(order)
    return [
        (str(v).strip() or None) if isinstance(v, str) or not pd.isna(v) else None for v in values
    ]
