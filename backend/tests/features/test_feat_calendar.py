"""Calendar features: event exposure with build-up, Fourier terms, weekdays, extension."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from pricelab.features.calendar import (
    EventCalendar,
    day_numbers,
    event_exposure,
    extended_calendar,
    fourier_terms,
    listed_matrix,
    weekday,
    weekly_event_exposure,
)
from pricelab.retail_calendar import build_calendar

CAL = EventCalendar(
    days={"sale": np.array([10, 11, 12]), "holiday": np.array([20])}, build_up={"sale": 3}
)


def test_build_up_ramps_linearly_into_the_event() -> None:
    days = np.arange(5, 15)
    exposure = event_exposure(days, CAL, ["sale"])[:, 0]
    expected = {5: 0, 6: 0, 7: 0.25, 8: 0.5, 9: 0.75, 10: 1, 11: 1, 12: 1, 13: 0, 14: 0}
    np.testing.assert_allclose(exposure, [expected[d] for d in days])


def test_events_without_build_up_are_indicators() -> None:
    exposure = event_exposure(np.arange(17, 23), CAL, ["holiday"])[:, 0]
    np.testing.assert_array_equal(exposure, [0, 0, 0, 1, 0, 0])


def test_listed_events_override_the_calendar_but_keep_the_ramp() -> None:
    days = np.array([9, 10, 30])
    listed = np.array([[False], [False], [True]])  # remove day 10, add day 30
    exposure = event_exposure(days, CAL, ["sale"], listed=listed)[:, 0]
    np.testing.assert_allclose(exposure, [0.75, 0.0, 1.0])


def test_weekly_exposure_is_the_average_over_the_week() -> None:
    exposure = weekly_event_exposure(np.array([7]), CAL, ["sale"])[0, 0]
    assert exposure == pytest.approx((0.25 + 0.5 + 0.75 + 1 + 1 + 1 + 0) / 7)


def test_listed_matrix_reads_tuples() -> None:
    matrix = listed_matrix([("a", "b"), (), ("b",)], ["a", "b", "c"])
    np.testing.assert_array_equal(matrix, [[1, 1, 0], [0, 0, 0], [0, 1, 0]])


def test_weekday_and_day_numbers() -> None:
    days = day_numbers(pd.to_datetime(["1970-01-01", "2024-01-01", "2024-12-29"]))
    np.testing.assert_array_equal(days[:1], [0])
    np.testing.assert_array_equal(weekday(days), [3, 0, 6])  # Thursday, Monday, Sunday


def test_a_shifted_cosine_is_a_combination_of_the_first_pair() -> None:
    days = np.arange(0, 800)
    waves = fourier_terms(days, 2)
    phase = 1.234
    target = 0.4 * np.cos(2 * np.pi * days / 365.25 - phase)
    coef = np.linalg.lstsq(waves, target, rcond=None)[0]
    np.testing.assert_allclose(coef, [0.4 * np.sin(phase), 0.4 * np.cos(phase), 0, 0], atol=1e-10)


def test_built_in_calendar_is_extended_into_the_future() -> None:
    table = build_calendar(date(2024, 1, 1), date(2024, 6, 30))
    calendar = extended_calendar(table, date(2024, 6, 30))
    bf_2024 = day_numbers(pd.to_datetime(["2024-11-29"]))[0]
    assert bf_2024 in calendar.days["black_friday"]
    assert calendar.build_up["black_friday"] == 7


def test_uploaded_calendar_is_not_extended() -> None:
    table = pd.DataFrame(
        {"date": pd.to_datetime(["2024-03-01"]), "event": pd.Series(["store_party"], dtype="str")}
    )
    calendar = extended_calendar(table, date(2024, 6, 30))
    assert calendar.keys == ("store_party",)
    assert calendar.build_up["store_party"] == 0
