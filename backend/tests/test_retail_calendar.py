"""The built-in Georgian calendar: Easter, Black Friday and the event table."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from pricelab.retail_calendar import (
    EVENTS,
    black_friday,
    build_calendar,
    event_label,
    event_spans,
    orthodox_easter,
)
from pricelab.schema import CALENDAR, check_table

# Orthodox Easter Sundays, from published church calendars.
KNOWN_EASTERS = [
    date(2000, 4, 30),
    date(2010, 4, 4),
    date(2017, 4, 16),
    date(2021, 5, 2),
    date(2022, 4, 24),
    date(2023, 4, 16),
    date(2024, 5, 5),
    date(2025, 4, 20),
    date(2026, 4, 12),
    date(2027, 5, 2),
    date(2028, 4, 16),
]


@pytest.mark.parametrize("easter", KNOWN_EASTERS, ids=str)
def test_orthodox_easter_matches_known_dates(easter: date) -> None:
    assert orthodox_easter(easter.year) == easter


def test_orthodox_easter_is_always_a_sunday_in_spring() -> None:
    for year in range(1900, 2100):
        day = orthodox_easter(year)
        assert day.weekday() == 6
        assert date(year, 4, 4) <= day <= date(year, 5, 8)


def test_orthodox_easter_rejects_out_of_range_years() -> None:
    with pytest.raises(ValueError, match="outside"):
        orthodox_easter(1000)


@pytest.mark.parametrize(
    ("year", "expected"),
    [(2023, date(2023, 11, 24)), (2024, date(2024, 11, 29)), (2025, date(2025, 11, 28))],
)
def test_black_friday_is_last_friday_of_november(year: int, expected: date) -> None:
    assert black_friday(year) == expected


def test_build_calendar_follows_the_table_spec() -> None:
    cal = build_calendar(date(2024, 1, 1), date(2025, 12, 31))
    assert check_table(CALENDAR, cal) == []
    assert set(cal["event"]) <= set(EVENTS)
    assert not cal.duplicated(["date", "event"]).any()


def test_build_calendar_contains_the_easter_weekend() -> None:
    cal = build_calendar(date(2025, 1, 1), date(2025, 12, 31))
    easter_days = cal.loc[cal["event"] == "easter", "date"].dt.date.tolist()
    assert easter_days == [
        date(2025, 4, 18),
        date(2025, 4, 19),
        date(2025, 4, 20),
        date(2025, 4, 21),
    ]


def test_build_calendar_respects_range_and_retail_choice() -> None:
    cal = build_calendar(date(2024, 11, 1), date(2024, 12, 20), retail_events=["black_friday"])
    assert cal["date"].min() >= pd.Timestamp("2024-11-01")
    assert cal["date"].max() <= pd.Timestamp("2024-12-20")
    assert "pre_new_year" not in set(cal["event"])
    assert (cal["event"] == "black_friday").sum() == 7


def test_build_calendar_rejects_unknown_retail_events() -> None:
    with pytest.raises(ValueError, match="unknown"):
        build_calendar(date(2024, 1, 1), date(2024, 2, 1), retail_events=["prime_day"])


def test_event_spans_group_consecutive_days() -> None:
    cal = build_calendar(date(2024, 1, 1), date(2025, 12, 31))
    spans = event_spans(cal)
    new_year = [s for s in spans if s.event == "new_year"]
    assert [(s.start, s.end) for s in new_year] == [
        (date(2024, 1, 1), date(2024, 1, 2)),
        (date(2025, 1, 1), date(2025, 1, 2)),
    ]
    assert all(s.kind == "holiday" for s in new_year)
    assert any(s.event == "black_friday" and s.kind == "retail" for s in spans)


def test_event_spans_without_kind_column() -> None:
    uploaded = pd.DataFrame(
        {"date": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-03-10"]), "event": "spring_sale"}
    )
    spans = event_spans(uploaded)
    assert len(spans) == 2
    assert spans[0].label == "Spring sale"
    assert spans[0].kind == "retail"


def test_event_label_for_unknown_key() -> None:
    assert event_label("easter").startswith("Orthodox Easter")
    assert event_label("summer_clearance") == "Summer clearance"
