"""The seasonal-naive baseline: "sales will be what they were on the same weekday a season ago".

For a forecast made at the end of training T, for the test day T + h, with season length m days
(Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, section 5.2):

    ŷ(T + h) = y(T + h − m·(k + 1)),   k = ⌊(h − 1)/m⌋

- m = 364 (52 weeks, so the weekday matches) when the training data reach back a full year
  before the test window: the forecast is the same weekday last year, which also carries last
  year's holiday pattern.
- Otherwise m = 7: the forecast repeats the last training week, weekday by weekday. It must
  *not* use the previous calendar week once that week lies inside the test window, because
  those sales were not known at the forecast origin.

Fallbacks, per row: the weekly value when last year's row is missing (a product that was not
yet sold then), then the product's mean daily sales over the last 28 training days, then 0.
Finally the forecast is capped at the day's stock when stock is known, since every model is
judged on sales and is given the same stock information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricelab.models.accuracy.predictive import whole_stock
from pricelab.models.accuracy.splits import Fold

YEAR_DAYS = 364
WEEK_DAYS = 7
RECENT_DAYS = 28


@dataclass(frozen=True)
class NaiveForecast:
    values: np.ndarray
    season_days: int
    label: str


def season_length(fold: Fold) -> int:
    """364 days when a full year of training data precedes the test window, else 7."""
    reaches_back_a_year = fold.test_start - pd.Timedelta(days=YEAR_DAYS) >= fold.train_start
    return YEAR_DAYS if reaches_back_a_year else WEEK_DAYS


def _lagged_sales(
    sales: pd.Series, dates: pd.Series, products: pd.Series, origin: pd.Timestamp, season: int
) -> np.ndarray:
    """y(T + h − m(k + 1)) looked up per row; NaN where that day/product has no record."""
    horizon = (dates - origin).dt.days.to_numpy()
    back = season * ((horizon - 1) // season + 1)
    source_dates = dates.to_numpy() - back.astype("timedelta64[D]")
    keys = pd.MultiIndex.from_arrays([source_dates, products.to_numpy()])
    return sales.reindex(keys).to_numpy(dtype=float)


def seasonal_naive(history: pd.DataFrame, test: pd.DataFrame, fold: Fold) -> NaiveForecast:
    """Seasonal-naive forecasts for the `test` rows from the training `history`.

    `history` has columns `date, product_id, units_sold` (training rows only); `test` has
    `date, product_id, stock_on_hand`.
    """
    known = history.loc[history["date"] <= fold.train_end]
    sales = known.groupby(["date", "product_id"])["units_sold"].sum()
    season = season_length(fold)
    dates, products = test["date"], test["product_id"]

    forecast = _lagged_sales(sales, dates, products, fold.train_end, season)
    if season != WEEK_DAYS:
        weekly = _lagged_sales(sales, dates, products, fold.train_end, WEEK_DAYS)
        forecast = np.where(np.isnan(forecast), weekly, forecast)

    recent_start = fold.train_end - pd.Timedelta(days=RECENT_DAYS - 1)
    recent_mean = (
        known.loc[known["date"] >= recent_start].groupby("product_id")["units_sold"].mean()
    )
    fallback = products.map(recent_mean).to_numpy(dtype=float)
    forecast = np.where(np.isnan(forecast), fallback, forecast)
    forecast = np.nan_to_num(forecast, nan=0.0)

    cap = whole_stock(test["stock_on_hand"].to_numpy(dtype=float))
    forecast = np.where(np.isnan(cap), forecast, np.minimum(forecast, cap))
    label = (
        "Seasonal naive (same weekday last year)"
        if season == YEAR_DAYS
        else "Seasonal naive (same weekday in the last training week)"
    )
    return NaiveForecast(values=forecast, season_days=season, label=label)
