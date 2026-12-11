"""Calendar features shared by the simulator and the models: events with build-up, seasonality.

The simulator and the models must use *identical* definitions, otherwise a model is misspecified
by construction and the validation would test the definitions instead of the statistics. So both
import the functions below.

Event exposure with build-up
----------------------------
For an event e with build-up length B_e (days), the exposure on day d is

    E_e(d) = 1                      if d is a day of the event,
           = 1 - k / (B_e + 1)      if the next day of the event is k days ahead, 1 <= k <= B_e,
           = 0                      otherwise.

So with B = 7 the week before Black Friday ramps up 1/8, 2/8, ..., 7/8 and the event itself
is 1. One coefficient h_e multiplies the whole profile: log demand rises by h_e on the event and
by a linearly growing fraction of h_e in the days before it. Events without build-up (most
public holidays) are plain 0/1 indicators. The ramp only looks forward: it needs the dates of
*future* event days, so a model stores the calendar (see `EventCalendar`).

Yearly seasonality
------------------
Fourier terms of the absolute day number t (days since 1970-01-01):

    sin(2 pi k t / 365.25), cos(2 pi k t / 365.25),  k = 1..K.

A seasonal curve A cos(2 pi (t - t_peak) / 365.25) is exactly a combination of the k = 1 pair,
so the simulator's seasonality is representable by the models' terms.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from pricelab.retail_calendar import EVENTS, build_calendar

DAYS_PER_YEAR = 365.25

BUILD_UP_DAYS: dict[str, int] = {
    "black_friday": 7,
    "pre_new_year": 7,
    "back_to_school": 7,
    "valentines_day": 3,
}
"""Days of pre-event build-up per event key. Events not listed (public holidays and uploaded
events) have none: their effect is on the day itself."""

CALENDAR_EXTENSION_DAYS = 400
"""How far past the data a built-in calendar is extended, so that build-ups (and predictions for
later dates) see the next occurrences of each event."""

WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def day_numbers(dates: pd.Series | pd.DatetimeIndex | np.ndarray) -> np.ndarray:
    """Whole days since 1970-01-01 as int64 (the time axis of every calendar feature)."""
    values = np.asarray(pd.to_datetime(dates)).astype("datetime64[D]")
    return values.astype(np.int64)


@dataclass(frozen=True)
class EventCalendar:
    """Sorted event days (as day numbers) per event key, plus each key's build-up length."""

    days: Mapping[str, np.ndarray]
    build_up: Mapping[str, int] = field(default_factory=dict)

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.days))

    @classmethod
    def from_table(cls, calendar: pd.DataFrame) -> EventCalendar:
        """From a calendar table (columns `date`, `event`), with the default build-up lengths."""
        if calendar.empty:
            return cls(days={}, build_up={})
        numbers = day_numbers(calendar["date"])
        events = calendar["event"].astype("str").to_numpy()
        days = {str(key): np.unique(numbers[events == key]) for key in sorted(set(events.tolist()))}
        return cls(days=days, build_up={k: BUILD_UP_DAYS.get(k, 0) for k in days})

    def last_day(self) -> int | None:
        ends = [int(d[-1]) for d in self.days.values() if len(d)]
        return max(ends) if ends else None


def extended_calendar(calendar: pd.DataFrame, data_end: date) -> EventCalendar:
    """The calendar of a dataset, extended into the future when it is the built-in one.

    When every event key is a built-in Georgian event, the built-in calendar (all its retail
    events) is appended for `CALENDAR_EXTENSION_DAYS` days after `data_end`, so that build-ups
    near the end of the data (an event that starts just after it) and predictions for later
    dates are right. Only events the model estimated are ever used, so extra keys are harmless.
    An uploaded calendar with unknown keys is used as it is.
    """
    keys = set(calendar["event"].astype("str")) if len(calendar) else set()
    if not keys or not keys <= set(EVENTS):
        return EventCalendar.from_table(calendar)
    future = build_calendar(
        data_end + timedelta(days=1), data_end + timedelta(days=CALENDAR_EXTENSION_DAYS)
    )
    combined = pd.concat([calendar[["date", "event"]], future[["date", "event"]]])
    return EventCalendar.from_table(combined.drop_duplicates())


def event_exposure(
    days: np.ndarray,
    calendar: EventCalendar,
    keys: Sequence[str],
    *,
    listed: np.ndarray | None = None,
) -> np.ndarray:
    """Exposure E_e(d) of each day to each event, shape (len(days), len(keys)).

    `listed`, when given, is a boolean matrix of the same shape saying which events are active
    on each row (a scenario's `events` column). It decides the event days themselves, so a
    what-if scenario can add or remove an event; the build-up ramp still comes from the calendar.
    """
    days = np.asarray(days, dtype=np.int64)
    out = np.zeros((len(days), len(keys)))
    for j, key in enumerate(keys):
        event_days = np.asarray(calendar.days.get(key, np.empty(0, dtype=np.int64)))
        on = listed[:, j] if listed is not None else np.isin(days, event_days)
        ramp = np.zeros(len(days))
        build_up = calendar.build_up.get(key, 0)
        if build_up > 0 and len(event_days):
            nxt = np.searchsorted(event_days, days, side="left")
            has_next = nxt < len(event_days)
            gap = np.where(has_next, event_days[np.minimum(nxt, len(event_days) - 1)] - days, -1)
            in_ramp = (gap >= 1) & (gap <= build_up)
            ramp = np.where(in_ramp, 1.0 - gap / (build_up + 1.0), 0.0)
        out[:, j] = np.where(on, 1.0, ramp)
    return out


def weekly_event_exposure(
    week_starts: np.ndarray, calendar: EventCalendar, keys: Sequence[str]
) -> np.ndarray:
    """Average daily exposure over the seven days starting at each week start."""
    week_starts = np.asarray(week_starts, dtype=np.int64)
    total = np.zeros((len(week_starts), len(keys)))
    for offset in range(7):
        total += event_exposure(week_starts + offset, calendar, keys)
    return total / 7.0


def fourier_terms(days: np.ndarray, order: int) -> np.ndarray:
    """Columns sin1, cos1, sin2, cos2, ... of the yearly cycle, shape (len(days), 2 * order)."""
    angle = 2.0 * np.pi * np.asarray(days, dtype=float) / DAYS_PER_YEAR
    columns = []
    for k in range(1, order + 1):
        columns.extend([np.sin(k * angle), np.cos(k * angle)])
    return np.column_stack(columns) if columns else np.empty((len(angle), 0))


def fourier_names(order: int) -> list[str]:
    return [f"{kind}{k}" for k in range(1, order + 1) for kind in ("sin", "cos")]


def weekday(days: np.ndarray) -> np.ndarray:
    """Day of week, Monday = 0 ... Sunday = 6 (1970-01-01 was a Thursday)."""
    return (np.asarray(days, dtype=np.int64) + 3) % 7


def listed_matrix(events: Iterable[tuple[str, ...]], keys: Sequence[str]) -> np.ndarray:
    """Boolean matrix (rows x keys): is event `keys[j]` in row i's tuple of active events?"""
    series = pd.Series(list(events), dtype=object)
    exploded = series.explode().dropna()  # empty tuples explode to NaN
    rows = exploded.index.to_numpy()
    values = exploded.astype("str").to_numpy()
    out = np.zeros((len(series), len(keys)), dtype=bool)
    for j, key in enumerate(keys):
        out[rows[values == key], j] = True
    return out
