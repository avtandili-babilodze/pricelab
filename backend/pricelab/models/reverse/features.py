"""Forecast rows for "will competitor k discount category c in week t?", leakage-free.

A row is (competitor k, category c, origin week o, horizon h), with target week t = o + h. Its
features are of two kinds:

- *State at the origin*, computed only from weeks ≤ o (everything known when the forecast is
  made at the end of week o):
      lag1          y in week o (did they discount the category last week?)
      rate4, rate13 share of discount weeks over the last 4 and 13 weeks
      weeks_since   weeks since their last discount week (0 = week o itself), capped at 52
      depth_lag1    their mean discounted depth in week o (0 when they did not discount)
      others_lag1   share of other competitors discounting the category in week o
      our_depth_lag1 our mean depth on the category in week o
      oos_lag1      their out-of-stock share in the category in week o
- *Facts about the target week known in advance*: the calendar (weeks_to_event, event_share,
  pre_event_share), the season (sin and cos of the week of the year) and the horizon h.

`last_year` = y in week t − 52 (before o, because h ≤ 8 < 52) is kept on every row for the
"same week last year" baseline, but it is *not* a model feature: it exists only for target
weeks a year after the data start, so "last year unknown" would act as a proxy for "early in
the data" and let a model learn a spurious time trend.

So no feature uses anything after the end of week o: the leakage test perturbs all data after an
origin and checks that the features of rows with that origin do not move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricelab.models.reverse.events import weekly_event_features
from pricelab.models.reverse.panel import WeekGrid

MAX_WEEKS_SINCE = 52.0
YEAR_WEEKS = 52

STATE_FEATURES = [
    "lag1",
    "rate4",
    "rate13",
    "weeks_since",
    "depth_lag1",
    "others_lag1",
    "our_depth_lag1",
    "oos_lag1",
]
TARGET_FEATURES = [
    "weeks_to_event",
    "event_share",
    "pre_event_share",
    "woy_sin",
    "woy_cos",
    "horizon",
]
FEATURES = STATE_FEATURES + TARGET_FEATURES


def week_features(grid: WeekGrid, calendar: pd.DataFrame, last_week: int) -> pd.DataFrame:
    """Calendar and season features for every week from the first history week to `last_week`,
    indexed by week number. Adds `quarter` (of the week's first day) for the regression."""
    weeks = np.arange(grid.first_week, last_week + 1)
    starts = grid.start_of(weeks)
    frame = weekly_event_features(starts, calendar).reset_index(drop=True)
    middle = starts + pd.Timedelta(days=3)
    angle = 2.0 * np.pi * (middle.day_of_year.to_numpy() - 1) / 365.25
    frame["woy_sin"], frame["woy_cos"] = np.sin(angle), np.cos(angle)
    frame["quarter"] = starts.quarter.to_numpy()
    frame["week_start"] = starts
    frame.index = pd.Index(weeks, name="week")
    return frame


def _wide(cells: pd.DataFrame, column: str) -> pd.DataFrame:
    return cells.pivot(index="week", columns=["competitor", "category"], values=column)


def origin_state(cells: pd.DataFrame) -> pd.DataFrame:
    """State features per (competitor, category, origin week), from weeks ≤ origin only.

    Every operation below is a backward-looking window along the week axis (rolling means,
    forward fill), which is what makes the features leakage-free by construction.
    """
    y = _wide(cells, "y")
    weeks = pd.DataFrame(
        np.repeat(y.index.to_numpy()[:, None], y.shape[1], axis=1), index=y.index, columns=y.columns
    )
    last_positive = weeks.where(y == 1.0).ffill()
    depth = _wide(cells, "depth").where(y == 1.0, 0.0).where(y.notna())
    state = {
        "lag1": y,
        "rate4": y.rolling(4, min_periods=1).mean(),
        "rate13": y.rolling(13, min_periods=1).mean(),
        "weeks_since": (weeks - last_positive).fillna(MAX_WEEKS_SINCE).clip(upper=MAX_WEEKS_SINCE),
        "depth_lag1": depth,
        "others_lag1": _wide(cells, "others_share"),
        "our_depth_lag1": _wide(cells, "our_depth"),
        "oos_lag1": _wide(cells, "out_of_stock"),
    }
    stacked = {
        name: frame.stack(level=["competitor", "category"], future_stack=True)
        for name, frame in state.items()
    }
    out = pd.DataFrame(stacked).reset_index().rename(columns={"week": "origin"})
    return out[["competitor", "category", "origin", *STATE_FEATURES]]


def forecast_rows(cells: pd.DataFrame, weeks: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """All (competitor, category, origin, h) rows for h = 1..horizon, with features and, where
    the target week is in the history, the label `y` and the target's discounted depth.

    The origins are every history week, so the last rows (origin −1) are the live forecast.
    """
    state = origin_state(cells)
    rows = pd.concat(
        [state.assign(horizon=float(h), target=state["origin"] + h) for h in range(1, horizon + 1)],
        ignore_index=True,
    )
    calendar = weeks.reindex(rows["target"].to_numpy())
    for column in ("weeks_to_event", "event_share", "pre_event_share", "woy_sin", "woy_cos"):
        rows[column] = calendar[column].to_numpy()

    labels = cells.set_index(["competitor", "category", "week"])[["y", "depth"]]
    target_keys = pd.MultiIndex.from_arrays([rows["competitor"], rows["category"], rows["target"]])
    rows["y"] = labels["y"].reindex(target_keys).to_numpy()
    rows["target_depth"] = labels["depth"].reindex(target_keys).to_numpy()
    year_keys = pd.MultiIndex.from_arrays(
        [rows["competitor"], rows["category"], rows["target"] - YEAR_WEEKS]
    )
    rows["last_year"] = labels["y"].reindex(year_keys).to_numpy()
    return rows.sort_values(["target", "competitor", "category", "horizon"], ignore_index=True)
