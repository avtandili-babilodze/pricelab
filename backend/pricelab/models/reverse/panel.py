"""From daily competitor prices to weekly panels: depth, discount flags and stock signals.

Discount depth of competitor k on product i, day t:

    depth = clip(1 − price / original_price, 0, 1)

When the competitor table has no list price (or a row lacks one), the reference is the highest
price that competitor charged for the product over the trailing 28 days, a common "regular
price" rule that uses only past prices. A day is *discounted* when depth ≥ the threshold.

Weeks are anchored on the forecast origin `as_of` (the last date with competitor data): week j
covers the days [as_of + 1 + 7j, as_of + 7 + 7j]. History weeks have j < 0, the last complete
one (j = −1) ends on as_of, and the forecast weeks are j = 0, 1, .... A partial first week is
dropped, so every history week has seven days.

Two weekly panels are built:

- product weeks (competitor, product, week): mean depth, whether any day was discounted, the
  out-of-stock share, and our own mean depth on that product: the explanatory regression's data;
- cell weeks (competitor, category, week): y = 1 if *at least one* product of the category was
  discounted on at least one day of the week (the forecast's definition of "they discount the
  category that week"), the mean depth over the discounted product-days, the out-of-stock share,
  our mean depth on the category and the share of *other* competitors with y = 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricelab.schema import Dataset

REFERENCE_WINDOW_DAYS = 28
DEFAULT_CATEGORY = "all"


@dataclass(frozen=True)
class WeekGrid:
    """Weeks anchored on the forecast origin (module docstring)."""

    as_of: pd.Timestamp
    first_week: int
    """Index of the first complete history week (negative)."""

    @property
    def anchor(self) -> pd.Timestamp:
        return self.as_of + pd.Timedelta(days=1)

    def week_of(self, dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        offset = (pd.DatetimeIndex(dates) - self.anchor).days.to_numpy()
        return np.floor_divide(offset, 7)

    def start_of(self, weeks: np.ndarray) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.anchor + pd.to_timedelta(7 * np.asarray(weeks), unit="D"))

    @property
    def history_weeks(self) -> np.ndarray:
        return np.arange(self.first_week, 0)


def make_grid(first_date: pd.Timestamp, as_of: pd.Timestamp) -> WeekGrid:
    anchor = as_of + pd.Timedelta(days=1)
    first_week = math.ceil((first_date - anchor).days / 7)
    return WeekGrid(as_of=as_of, first_week=first_week)


def product_categories(dataset: Dataset) -> pd.Series:
    """Category per product id (the default category when the catalogue has none)."""
    products = dataset.products
    ids = products["product_id"].astype("str")
    if "category" not in products.columns:
        return pd.Series(DEFAULT_CATEGORY, index=ids)
    return pd.Series(
        products["category"].astype("str").fillna(DEFAULT_CATEGORY).to_numpy(), index=ids
    )


def _trailing_max_price(frame: pd.DataFrame) -> pd.Series:
    """Highest price over the trailing 28 days per (competitor, product): a causal list price."""
    wide = frame.pivot_table(
        index="date", columns=["competitor", "product_id"], values="price", aggfunc="max"
    )
    days = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    rolling = wide.reindex(days).rolling(REFERENCE_WINDOW_DAYS, min_periods=1).max()
    stacked = rolling.stack(level=["competitor", "product_id"], future_stack=True)
    keys = pd.MultiIndex.from_arrays([frame["date"], frame["competitor"], frame["product_id"]])
    return pd.Series(stacked.reindex(keys).to_numpy(), index=frame.index)


def competitor_daily(dataset: Dataset, threshold: float) -> tuple[pd.DataFrame, bool]:
    """Daily rows `date, competitor, product_id, category, depth, discounted, out_of_stock`.

    Returns the table and whether the trailing-maximum reference price had to be used.
    """
    source = dataset.competitor_prices
    if source is None or source.empty:
        raise ValueError("no competitor data")
    n = len(source)
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(source["date"]).to_numpy(),
            "competitor": source["competitor"].astype("str").to_numpy(),
            "product_id": source["product_id"].astype("str").to_numpy(),
            "price": source["price"].astype(float).to_numpy(),
            "listed": (
                source["original_price"].astype(float).to_numpy()
                if "original_price" in source.columns
                else np.full(n, np.nan)
            ),
            "in_stock": (
                source["in_stock"].astype("boolean").fillna(True).to_numpy(dtype=bool)
                if "in_stock" in source.columns
                else np.ones(n, dtype=bool)
            ),
        }
    )
    frame = frame.loc[frame["price"] > 0].reset_index(drop=True)
    needs_fallback = ~(frame["listed"] > 0)
    reference = frame["listed"]
    if needs_fallback.any():
        reference = reference.where(~needs_fallback, _trailing_max_price(frame))
    frame["depth"] = np.clip(1.0 - frame["price"] / reference, 0.0, 1.0)
    # A tiny tolerance so that a 5% discount stored as 0.0499999 still counts at 5%.
    frame["discounted"] = frame["depth"] >= threshold - 1e-9
    frame["out_of_stock"] = (~frame["in_stock"]).astype(float)
    categories = product_categories(dataset)
    frame["category"] = frame["product_id"].map(categories).fillna(DEFAULT_CATEGORY)
    columns = [
        "date",
        "competitor",
        "product_id",
        "category",
        "depth",
        "discounted",
        "out_of_stock",
    ]
    return frame[columns], bool(needs_fallback.any())


def our_daily_depth(dataset: Dataset) -> pd.DataFrame:
    """Our own discount depth per (date, product_id); 0 when there is no list price."""
    sales = dataset.own_sales
    price = sales["price"].astype(float)
    listed = (
        sales["original_price"].astype(float).fillna(price)
        if "original_price" in sales.columns
        else price
    )
    return pd.DataFrame(
        {
            "date": pd.to_datetime(sales["date"]).to_numpy(),
            "product_id": sales["product_id"].astype("str").to_numpy(),
            "our_depth": np.clip(1.0 - (price / listed).to_numpy(), 0.0, 1.0),
        }
    )


def _in_history(frame: pd.DataFrame, grid: WeekGrid) -> pd.DataFrame:
    weeks = grid.week_of(frame["date"])
    keep = (weeks >= grid.first_week) & (weeks <= -1)
    return frame.loc[keep].assign(week=weeks[keep])


def product_weeks(daily: pd.DataFrame, our: pd.DataFrame, grid: WeekGrid) -> pd.DataFrame:
    """Weekly panel per (competitor, product): see the module docstring."""
    history = _in_history(daily, grid)
    panel = (
        history.groupby(["competitor", "product_id", "week"], sort=True)
        .agg(
            category=("category", "first"),
            depth=("depth", "mean"),
            discounted=("discounted", "max"),
            out_of_stock=("out_of_stock", "mean"),
            n_days=("depth", "size"),
        )
        .reset_index()
    )
    ours = _in_history(our, grid).groupby(["product_id", "week"])["our_depth"].mean()
    keys = pd.MultiIndex.from_arrays([panel["product_id"], panel["week"]])
    panel["our_depth"] = ours.reindex(keys).to_numpy()
    panel["discounted"] = panel["discounted"].astype(float)
    return panel


def cell_weeks(daily: pd.DataFrame, our: pd.DataFrame, grid: WeekGrid) -> pd.DataFrame:
    """Weekly panel per (competitor, category) on the full grid of history weeks.

    Weeks in which a competitor listed nothing in the category have y = NaN (no data).
    """
    history = _in_history(daily, grid)
    history = history.assign(discounted_depth=history["depth"] * history["discounted"])
    cells = history.groupby(["competitor", "category", "week"], sort=True).agg(
        y=("discounted", "max"),
        discounted_depth=("discounted_depth", "sum"),
        n_discounted=("discounted", "sum"),
        out_of_stock=("out_of_stock", "mean"),
    )
    pairs = cells.index.droplevel("week").unique()
    full = pd.MultiIndex.from_tuples(
        [(k, c, w) for k, c in pairs for w in grid.history_weeks],
        names=["competitor", "category", "week"],
    )
    cells = cells.reindex(full).reset_index()
    cells["y"] = cells["y"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cells["depth"] = cells["discounted_depth"] / cells["n_discounted"]

    category_of = daily.drop_duplicates("product_id").set_index("product_id")["category"]
    ours = _in_history(our, grid)
    ours = ours.assign(category=ours["product_id"].map(category_of).fillna(DEFAULT_CATEGORY))
    our_by_cell = ours.groupby(["category", "week"])["our_depth"].mean()
    keys = pd.MultiIndex.from_arrays([cells["category"], cells["week"]])
    cells["our_depth"] = our_by_cell.reindex(keys).to_numpy()

    by_category = cells.groupby(["category", "week"])["y"]
    total, listed = by_category.transform("sum"), by_category.transform("count")
    own, own_listed = cells["y"].fillna(0.0), cells["y"].notna().astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cells["others_share"] = (total - own) / (listed - own_listed)
    return cells[
        [
            "competitor",
            "category",
            "week",
            "y",
            "depth",
            "out_of_stock",
            "our_depth",
            "others_share",
        ]
    ]


def discount_week_rates(
    daily: pd.DataFrame, grid: WeekGrid, thresholds: tuple[float, ...]
) -> dict[float, float]:
    """Share of (competitor, category, history week) cells that count as discount weeks, per
    threshold. A cell-week counts when its deepest product-day discount reaches the threshold,
    so one grouping answers every threshold."""
    history = _in_history(daily, grid)
    deepest = history.groupby(["competitor", "category", "week"])["depth"].max().to_numpy()
    return {t: float(np.mean(deepest >= t - 1e-9)) for t in thresholds}
