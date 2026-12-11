"""The derived features of PLAN 5.1 as a readable table (for tree models and reports).

The forward models use `features.design`; this table offers the same information in the form a
machine-learning model or a person would want: one named column per feature, NaN where an input
is missing (tree models handle that), no per-category interactions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricelab.features.calendar import day_numbers, weekday
from pricelab.features.design import FeatureSpec, _exposure, product_codes

MAX_EVENT_DISTANCE = 366
"""Days to or since an event are capped here (also used when there is no such event)."""


def derived_features(scenario: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """One row per scenario row with:

    - `discount_depth` = 1 - price / original_price (0 when not discounted);
    - `log_rel_price` = log(price / p̄_i), the product's price relative to its typical price;
    - `competitor_gap` = log(price / cheapest in-stock competitor price);
    - `competitor_oos_share`; `own_low_stock` (1/0; NaN without stock data);
    - `event:<e>` exposure with build-up, `days_to:<e>` and `days_since:<e>` for each event the
      spec knows (capped at 366);
    - `day_of_week` (Monday = 0) and `week_of_year`.
    """
    codes = product_codes(spec, scenario["product_id"].astype("str"))
    price = scenario["price"].to_numpy(dtype=float)
    original = scenario["original_price"].to_numpy(dtype=float)
    q = scenario["competitor_price"].to_numpy(dtype=float)
    stock = scenario["stock_on_hand"].to_numpy(dtype=float)
    days = day_numbers(scenario["date"])
    out = pd.DataFrame(
        {
            "discount_depth": np.clip(1.0 - price / original, 0.0, 1.0),
            "log_rel_price": np.log(price / spec.ref_price[codes]),
            "competitor_gap": np.log(price / q),
            "competitor_oos_share": scenario["competitor_out_of_stock_share"].to_numpy(dtype=float),
            "own_low_stock": np.where(
                np.isfinite(stock),
                ((stock > 0) & (stock <= spec.low_stock_threshold[codes])).astype(float),
                np.nan,
            ),
            "day_of_week": weekday(days),
            "week_of_year": pd.DatetimeIndex(scenario["date"]).isocalendar().week.to_numpy(),
        },
        index=scenario.index,
    )
    if spec.events:
        exposure = _exposure(scenario, spec, days)
        for j, key in enumerate(spec.events):
            out[f"event:{key}"] = exposure[:, j]
            to_next, since_last = _event_distances(days, spec.calendar.days[key])
            out[f"days_to:{key}"] = to_next
            out[f"days_since:{key}"] = since_last
    return out


def _event_distances(days: np.ndarray, event_days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Days until the next event day (0 on the day) and since the last one, capped."""
    if len(event_days) == 0:
        cap = np.full(len(days), MAX_EVENT_DISTANCE)
        return cap, cap.copy()
    nxt = np.searchsorted(event_days, days, side="left")
    prv = np.searchsorted(event_days, days, side="right") - 1
    to_next = np.where(
        nxt < len(event_days), event_days[np.minimum(nxt, len(event_days) - 1)] - days, 10**6
    )
    since = np.where(prv >= 0, days - event_days[np.maximum(prv, 0)], 10**6)
    return np.minimum(to_next, MAX_EVENT_DISTANCE), np.minimum(since, MAX_EVENT_DISTANCE)
