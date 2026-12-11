"""The shared interface of a fitted demand model, and the scenario table it predicts from.

Three packages meet here:

- `models.forward` (M0-M4) *produces* fitted models that satisfy `DemandModel`;
- `optimize` (what-if, best price) and `models.accuracy` (backtest) *consume* them;
- all of them describe "a product on some days, under some conditions" with the same
  **scenario table** (`SCENARIO_COLUMNS`), built from history by `scenario_from_history`.

Keeping this one definition shared is what lets the packages be built and tested separately.

Shared definitions (the simulator uses the same ones, so its truth matches the features):

- **Cheapest in-stock competitor price** `competitor_price`: the lowest price among competitors
  that have the product in stock that day. If none has it in stock, the lowest listed price is
  used, so the variable stays defined, and `competitor_out_of_stock_share` = 1 says that nobody
  can actually sell it.
- **Competitor out-of-stock share**: competitors out of stock / competitors listing the product.
- Both are `NaN` when the dataset has no competitor data for that product and day.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from pricelab.schema import Dataset, ModelId

SCENARIO_COLUMNS: tuple[str, ...] = (
    "date",  # datetime64, one row per product per day
    "product_id",  # str
    "price",  # float > 0, our selling price
    "original_price",  # float > 0, our list price
    "competitor_price",  # float, cheapest in-stock competitor price (NaN: no competitor data)
    "competitor_out_of_stock_share",  # float in [0, 1] (NaN: no competitor data)
    "stock_on_hand",  # float, stock at the start of the day (NaN: unknown)
    "cost",  # float, unit cost (NaN: unknown)
    "events",  # tuple[str, ...], event keys active that day
)
"""Columns of a scenario table. History tables (from `scenario_from_history`) also carry
`units_sold` and `stockout`, which models use for fitting and backtests use as the truth."""


@runtime_checkable
class DemandModel(Protocol):
    """A fitted demand model: expected demand for any scenario, plus parameter uncertainty.

    Implementations must be picklable (the API stores them with joblib), so no lambdas or open
    resources as attributes.
    """

    model_id: ModelId
    param_names: list[str]
    params: np.ndarray
    """Point estimates, shape (k,)."""
    cov: np.ndarray
    """Estimated covariance of `params`, shape (k, k) (cluster-robust where the model has it)."""
    dispersion: float | None
    """Negative-binomial size θ (variance = μ + μ²/θ); None for a model without one (Poisson)."""

    def predict_mean(self, scenario: pd.DataFrame, params: np.ndarray | None = None) -> np.ndarray:
        """Expected *demand* (before the stock cap) for each row of a scenario table.

        `params=None` uses the point estimates. A 1-D `params` of shape (k,) returns shape (n,);
        a 2-D array of draws, shape (d, k), returns shape (d, n). Products not seen in training
        raise `pricelab.errors.InvalidInput`. Columns the model does not use may be NaN.
        """
        ...

    def elasticity(self, product_id: str, params: np.ndarray | None = None) -> np.ndarray:
        """The own-price elasticity that applies to a product (scalar array, or one per draw)."""
        ...

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """`n` parameter draws for the parametric bootstrap, shape (n, k)."""
        ...


def competitor_summary(competitor_prices: pd.DataFrame) -> pd.DataFrame:
    """Per (date, product_id): cheapest in-stock competitor price and the out-of-stock share.

    Returns columns `date, product_id, competitor_price, competitor_out_of_stock_share,
    n_competitors`. See the module docstring for the definitions.
    """
    frame = competitor_prices[["date", "product_id", "price"]].copy()
    in_stock = (
        competitor_prices["in_stock"].astype(bool)
        if "in_stock" in competitor_prices.columns
        else pd.Series(True, index=competitor_prices.index)
    )
    frame["in_stock"] = in_stock.to_numpy()
    frame["price_if_in_stock"] = frame["price"].where(frame["in_stock"])
    grouped = frame.groupby(["date", "product_id"], sort=True)
    summary = grouped.agg(
        cheapest_in_stock=("price_if_in_stock", "min"),
        cheapest_listed=("price", "min"),
        n_competitors=("price", "size"),
        n_in_stock=("in_stock", "sum"),
    ).reset_index()
    summary["competitor_price"] = summary["cheapest_in_stock"].fillna(summary["cheapest_listed"])
    summary["competitor_out_of_stock_share"] = (
        1.0 - summary["n_in_stock"] / summary["n_competitors"]
    )
    return summary[
        ["date", "product_id", "competitor_price", "competitor_out_of_stock_share", "n_competitors"]
    ]


def scenario_from_history(dataset: Dataset) -> pd.DataFrame:
    """The dataset's own history as a scenario table, one row per own_sales row.

    Adds `units_sold` and `stockout` (sales limited by stock). Missing optional inputs become
    NaN: no competitor table, no stock, no cost. Unit cost falls back from `own_sales.cost` to
    `products.unit_cost`.
    """
    sales = dataset.own_sales
    out = pd.DataFrame(
        {
            "date": sales["date"].to_numpy(),
            "product_id": sales["product_id"].astype("str").to_numpy(),
            "price": sales["price"].astype(float).to_numpy(),
            "units_sold": sales["units_sold"].astype(float).to_numpy(),
        }
    )
    out["original_price"] = (
        sales["original_price"].astype(float).fillna(sales["price"]).to_numpy()
        if "original_price" in sales.columns
        else out["price"]
    )
    out["stock_on_hand"] = (
        sales["stock_on_hand"].astype(float).to_numpy() if "stock_on_hand" in sales else np.nan
    )
    if "stockout" in sales.columns and sales["stockout"].notna().any():
        out["stockout"] = sales["stockout"].fillna(False).astype(bool).to_numpy()
    else:
        out["stockout"] = (out["units_sold"] >= out["stock_on_hand"]).to_numpy()  # NaN -> False

    cost = sales["cost"].astype(float) if "cost" in sales.columns else None
    unit_cost = (
        dataset.products.set_index("product_id")["unit_cost"].astype(float)
        if "unit_cost" in dataset.products.columns
        else None
    )
    out["cost"] = np.nan
    if cost is not None:
        out["cost"] = cost.to_numpy()
    if unit_cost is not None:
        out["cost"] = out["cost"].fillna(out["product_id"].map(unit_cost))

    if dataset.competitor_prices is not None and len(dataset.competitor_prices):
        summary = competitor_summary(dataset.competitor_prices)
        summary["product_id"] = summary["product_id"].astype("str")
        out = out.merge(
            summary.drop(columns="n_competitors"), on=["date", "product_id"], how="left"
        )
    else:
        out["competitor_price"] = np.nan
        out["competitor_out_of_stock_share"] = np.nan

    events_by_day = (
        dataset.calendar.groupby("date")["event"].agg(lambda e: tuple(sorted(set(e))))
        if len(dataset.calendar)
        else pd.Series(dtype=object)
    )
    lookup = events_by_day.to_dict()
    out["events"] = [lookup.get(day, ()) for day in out["date"]]
    return out[[*SCENARIO_COLUMNS, "units_sold", "stockout"]]
