"""Holidays and retail events: the built-in Georgian calendar and helpers for any calendar table."""

from __future__ import annotations

import pandas as pd

from pricelab.retail_calendar.georgia import (
    EVENTS,
    RETAIL_EVENTS,
    EventDef,
    black_friday,
    build_calendar,
    event_label,
    orthodox_easter,
)
from pricelab.schema.datasets import CalendarEvent

__all__ = [
    "EVENTS",
    "RETAIL_EVENTS",
    "EventDef",
    "black_friday",
    "build_calendar",
    "event_label",
    "event_spans",
    "orthodox_easter",
]


def event_spans(calendar: pd.DataFrame) -> list[CalendarEvent]:
    """Collapse a calendar table (one row per event day) into date spans, one per occurrence.

    Consecutive days of the same event become one span; a gap of a day or more starts a new one.
    Events without a `kind` column (uploaded calendars) count as retail events unless they are
    known Georgian holidays.
    """
    spans: list[CalendarEvent] = []
    if calendar.empty:
        return spans
    has_kind = "kind" in calendar.columns
    for key, group in calendar.groupby("event", sort=True):
        days = pd.DatetimeIndex(group["date"]).sort_values().unique()
        new_span = days.to_series().diff() != pd.Timedelta(days=1)
        for _, run in days.to_series().groupby(new_span.cumsum()):
            known = EVENTS.get(str(key))
            kind = str(group["kind"].iloc[0]) if has_kind else (known.kind if known else "retail")
            spans.append(
                CalendarEvent(
                    event=str(key),
                    label=event_label(str(key)),
                    kind="holiday" if kind == "holiday" else "retail",
                    start=run.iloc[0].date(),
                    end=run.iloc[-1].date(),
                )
            )
    return sorted(spans, key=lambda s: (s.start, s.event))
