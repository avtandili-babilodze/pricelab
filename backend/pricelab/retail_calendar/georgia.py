"""The built-in Georgian retail calendar (PLAN section 5.2): public holidays and retail events.

Orthodox Easter is computed with Meeus' Julian algorithm, which gives the date in the Julian
calendar, and then converted to the Gregorian calendar by adding the gap between the two
calendars (13 days for 1900-2099).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import pandas as pd

EventKind = Literal["holiday", "retail"]


@dataclass(frozen=True)
class EventDef:
    key: str
    label: str
    kind: EventKind


EVENTS: dict[str, EventDef] = {
    e.key: e
    for e in (
        # Public holidays.
        EventDef("new_year", "New Year", "holiday"),
        EventDef("orthodox_christmas", "Orthodox Christmas", "holiday"),
        EventDef("epiphany", "Epiphany", "holiday"),
        EventDef("mothers_day", "Mother's Day", "holiday"),
        EventDef("womens_day", "International Women's Day", "holiday"),
        EventDef("unity_day", "National Unity Day", "holiday"),
        EventDef("easter", "Orthodox Easter (Good Friday to Easter Monday)", "holiday"),
        EventDef("victory_day", "Victory Day", "holiday"),
        EventDef("st_andrews_day", "St Andrew's Day", "holiday"),
        EventDef("independence_day", "Independence Day", "holiday"),
        EventDef("mariamoba", "Mariamoba", "holiday"),
        EventDef("svetitskhovloba", "Svetitskhovloba", "holiday"),
        EventDef("giorgoba", "Giorgoba", "holiday"),
        # Retail events.
        EventDef("black_friday", "Black Friday week", "retail"),
        EventDef("pre_new_year", "Pre-New-Year shopping", "retail"),
        EventDef("valentines_day", "Valentine's Day", "retail"),
        EventDef("back_to_school", "Back to school", "retail"),
    )
}

RETAIL_EVENTS: tuple[str, ...] = tuple(k for k, e in EVENTS.items() if e.kind == "retail")

# Fixed-date public holidays: (key, month, day).
_FIXED_HOLIDAYS: tuple[tuple[str, int, int], ...] = (
    ("new_year", 1, 1),
    ("new_year", 1, 2),
    ("orthodox_christmas", 1, 7),
    ("epiphany", 1, 19),
    ("mothers_day", 3, 3),
    ("womens_day", 3, 8),
    ("unity_day", 4, 9),
    ("victory_day", 5, 9),
    ("st_andrews_day", 5, 12),
    ("independence_day", 5, 26),
    ("mariamoba", 8, 28),
    ("svetitskhovloba", 10, 14),
    ("giorgoba", 11, 23),
)


def orthodox_easter(year: int) -> date:
    """Orthodox Easter Sunday as a Gregorian date.

    Meeus' Julian algorithm:
        a = year mod 4, b = year mod 7, c = year mod 19
        d = (19c + 15) mod 30
        e = (2a + 4b - d + 34) mod 7
        month = (d + e + 114) div 31, day = (d + e + 114) mod 31 + 1   (Julian calendar)
    The Julian calendar lags the Gregorian one by (year div 100) - (year div 400) - 2 days,
    which is 13 days from 1900 to 2099. (The formula holds for March to May dates, which is
    always where Easter falls.)
    """
    if not 1583 <= year <= 4099:
        raise ValueError(f"year {year} is outside the supported range 1583-4099")
    a, b, c = year % 4, year % 7, year % 19
    d = (19 * c + 15) % 30
    e = (2 * a + 4 * b - d + 34) % 7
    month, day = divmod(d + e + 114, 31)
    julian_offset = year // 100 - year // 400 - 2
    return date(year, month, day + 1) + timedelta(days=julian_offset)


def black_friday(year: int) -> date:
    """The last Friday of November."""
    last_day = date(year, 11, 30)
    return last_day - timedelta(days=(last_day.weekday() - 4) % 7)


def _span(first: date, last: date) -> Iterator[date]:
    day = first
    while day <= last:
        yield day
        day += timedelta(days=1)


def _event_days(year: int, retail_events: frozenset[str]) -> Iterator[tuple[date, str]]:
    for key, month, day in _FIXED_HOLIDAYS:
        yield date(year, month, day), key
    easter = orthodox_easter(year)
    for day in _span(easter - timedelta(days=2), easter + timedelta(days=1)):
        yield day, "easter"
    if "black_friday" in retail_events:
        friday = black_friday(year)
        for day in _span(friday - timedelta(days=3), friday + timedelta(days=3)):
            yield day, "black_friday"
    if "pre_new_year" in retail_events:
        for day in _span(date(year, 12, 15), date(year, 12, 31)):
            yield day, "pre_new_year"
    if "valentines_day" in retail_events:
        for day in _span(date(year, 2, 10), date(year, 2, 14)):
            yield day, "valentines_day"
    if "back_to_school" in retail_events:
        for day in _span(date(year, 9, 5), date(year, 9, 15)):
            yield day, "back_to_school"


def build_calendar(
    start: date, end: date, *, retail_events: Iterable[str] | None = None
) -> pd.DataFrame:
    """All event days between `start` and `end` inclusive, one row per (date, event).

    Columns follow the `calendar` table spec: `date` (datetime64), `event` and `kind` (strings).
    `retail_events` chooses which retail events to include (default: all of them); public
    holidays are always included.
    """
    if end < start:
        raise ValueError("end must not be before start")
    chosen = frozenset(RETAIL_EVENTS if retail_events is None else retail_events)
    unknown = chosen - set(RETAIL_EVENTS)
    if unknown:
        raise ValueError(f"unknown retail events: {sorted(unknown)}")
    rows = [
        (day, key, EVENTS[key].kind)
        for year in range(start.year, end.year + 1)
        for day, key in _event_days(year, chosen)
        if start <= day <= end
    ]
    frame = pd.DataFrame(rows, columns=["date", "event", "kind"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.astype({"event": "str", "kind": "str"})
    return frame.sort_values(["date", "event"], ignore_index=True)


def event_label(key: str) -> str:
    """Display name for an event key; unknown (uploaded) events get a tidied key."""
    event = EVENTS.get(key)
    return event.label if event else key.replace("_", " ").capitalize()
