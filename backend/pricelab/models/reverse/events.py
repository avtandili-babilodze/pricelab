"""Calendar features for competitor behaviour: how far away is the next retail event?

Only *retail* events (Black Friday week, the pre-New-Year window, Valentine's Day, back to
school, and any uploaded event not known to be a public holiday) count, because those are the
dates shops plan discounts around; a public holiday such as Giorgoba is not a discount event for
an electronics shop. Per day d, with the retail-event spans [start_e, end_e]:

    event_active(d)  = 1 if d lies in some span
    days_to_event(d) = min over spans with start_e ≥ d of (start_e − d)       (∞ if none)
    pre_event(d)     = 1 if not active and 1 ≤ days_to_event(d) ≤ 14

Weekly versions average the daily ones over the 7 days of the week, and `weeks_to_event` is
days_to_event at the week's first day, divided by 7 and capped at 8 (further away than eight
weeks is treated as "not soon"). The calendar is known in advance, so these features may be
computed for future weeks without leakage; `extend_calendar` adds the built-in events after the
end of the data so that the forecast weeks have them.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from pricelab.retail_calendar import EVENTS, build_calendar, event_spans

PRE_EVENT_DAYS = 14
MAX_WEEKS_TO_EVENT = 8.0


def retail_spans(calendar: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Start and end dates (datetime64[D]) of retail-event spans, sorted by start."""
    spans = [s for s in event_spans(calendar) if s.kind == "retail"]
    starts = np.array([s.start for s in spans], dtype="datetime64[D]")
    ends = np.array([s.end for s in spans], dtype="datetime64[D]")
    order = np.argsort(starts, kind="stable")
    return starts[order], ends[order]


def extend_calendar(calendar: pd.DataFrame, until: pd.Timestamp) -> pd.DataFrame:
    """The calendar plus built-in events after its last date, up to `until`.

    Only event keys that already occur in the calendar *and* are built-in Georgian events can
    be extended (an uploaded custom event has no known rule for next year's date).
    """
    if calendar.empty:
        return calendar
    last = pd.Timestamp(calendar["date"].max())
    if last >= until:
        return calendar
    present = set(calendar["event"].astype(str))
    retail = sorted(k for k in present if k in EVENTS and EVENTS[k].kind == "retail")
    future = build_calendar((last + timedelta(days=1)).date(), until.date(), retail_events=retail)
    future = future.loc[future["event"].isin(present)]
    columns = [c for c in calendar.columns if c in future.columns]
    return pd.concat([calendar, future[columns]], ignore_index=True)


def daily_event_features(days: pd.DatetimeIndex, calendar: pd.DataFrame) -> pd.DataFrame:
    """`event_active`, `days_to_event` and `pre_event` for each day (formulas above)."""
    starts, ends = retail_spans(calendar)
    day = days.to_numpy().astype("datetime64[D]")
    if len(starts) == 0:
        return pd.DataFrame(
            {"event_active": 0.0, "days_to_event": np.inf, "pre_event": 0.0}, index=days
        )
    # Latest span starting on or before d; overlapping spans are handled by a running max end.
    last_started = np.searchsorted(starts, day, side="right") - 1
    running_end = np.maximum.accumulate(ends)
    active = (last_started >= 0) & (day <= running_end[np.clip(last_started, 0, None)])
    next_start = np.searchsorted(starts, day, side="left")
    has_next = next_start < len(starts)
    gap = (starts[np.clip(next_start, 0, len(starts) - 1)] - day).astype(float)
    days_to = np.where(has_next, gap, np.inf)
    pre = ~active & (days_to >= 1) & (days_to <= PRE_EVENT_DAYS)
    return pd.DataFrame(
        {
            "event_active": active.astype(float),
            "days_to_event": days_to,
            "pre_event": pre.astype(float),
        },
        index=days,
    )


def weekly_event_features(week_starts: pd.DatetimeIndex, calendar: pd.DataFrame) -> pd.DataFrame:
    """Per week (indexed by its first day): `event_share`, `pre_event_share`, `weeks_to_event`."""
    days = pd.DatetimeIndex(
        np.repeat(week_starts.to_numpy(), 7)
        + np.tile(np.arange(7), len(week_starts)) * np.timedelta64(1, "D")
    )
    daily = daily_event_features(days, calendar)
    week = np.repeat(np.arange(len(week_starts)), 7)
    shares = daily[["event_active", "pre_event"]].groupby(week).mean()
    first_day = daily["days_to_event"].to_numpy()[::7]
    return pd.DataFrame(
        {
            "event_share": shares["event_active"].to_numpy(),
            "pre_event_share": shares["pre_event"].to_numpy(),
            "weeks_to_event": np.minimum(first_day / 7.0, MAX_WEEKS_TO_EVENT),
        },
        index=week_starts,
    )
