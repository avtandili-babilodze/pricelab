"""Parsing raw cells: numbers in any style, dates in any order, yes/no flags, product codes."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from pricelab.ingest.parsing import (
    date_like_share,
    parse_bools,
    parse_dates,
    parse_numbers,
    parse_strings,
)


def numbers(values: list[object]) -> list[float | None]:
    parsed = parse_numbers(pd.Series(values, dtype=object)).values
    return [None if np.isnan(v) else v for v in parsed]


def test_decimal_comma_with_space_thousands() -> None:
    assert numbers(["1 299,50", "12,5", "1 299,00", "₾ 3,00"]) == [1299.5, 12.5, 1299.0, 3.0]


def test_decimal_point_with_comma_thousands() -> None:
    assert numbers(["1,299.50", "12.5", "1,299", "(5.00)", "10%"]) == [
        1299.5,
        12.5,
        1299.0,
        -5.0,
        10.0,
    ]


def test_dot_thousands_with_decimal_comma() -> None:
    assert numbers(["1.299,50", "2.000.000,00"]) == [1299.5, 2_000_000.0]


def test_unreadable_and_blank_numbers() -> None:
    parsed = parse_numbers(pd.Series(["10", "abc", "", None, "n/a", "-"], dtype=object))
    assert parsed.values.tolist()[0] == 10.0
    assert parsed.values.iloc[1:].isna().all()
    assert parsed.n_failed == 1  # only "abc"; blanks and NA tokens are missing, not failures
    assert parsed.failed_examples == ("abc",)


def test_infinity_is_a_failure() -> None:
    parsed = parse_numbers(pd.Series([1.0, np.inf, 3.0]))
    assert parsed.n_failed == 1
    assert parsed.values.isna().tolist() == [False, True, False]


def test_numeric_and_text_cells_mixed() -> None:
    assert numbers([1299, "1 299,00", 12.5]) == [1299.0, 1299.0, 12.5]


def test_iso_dates_and_times_become_midnight() -> None:
    parsed = parse_dates(pd.Series(["2024-01-05", "2024-01-06 13:45:00", "2024-01-07T08:00"]))
    assert parsed.values.tolist() == list(
        pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07"])
    )
    assert parsed.values.dtype == "datetime64[ns]"
    assert parsed.n_failed == 0


def test_day_first_dates_are_detected() -> None:
    parsed = parse_dates(pd.Series(["05.01.2024", "06.01.2024", "13.01.2024"]))
    assert parsed.values.dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-05",
        "2024-01-06",
        "2024-01-13",
    ]
    assert parsed.order == "dmy"
    assert not parsed.ambiguous


def test_month_first_dates_are_detected() -> None:
    parsed = parse_dates(pd.Series(["01/05/2024", "01/13/2024", "02/20/2024"]))
    assert parsed.values.dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-05",
        "2024-01-13",
        "2024-02-20",
    ]
    assert parsed.order == "mdy"


@pytest.mark.parametrize(
    ("texts", "expected_first", "order"),
    [
        # Twelve consecutive days written month-first: only that reading is a daily sequence.
        ([f"01/{d:02d}/2024" for d in range(1, 13)], "2024-01-01", "mdy"),
        ([f"{d:02d}/01/2024" for d in range(1, 13)], "2024-01-01", "dmy"),
    ],
)
def test_ambiguous_dates_resolved_by_regularity(
    texts: list[str], expected_first: str, order: str
) -> None:
    parsed = parse_dates(pd.Series(texts))
    assert parsed.ambiguous
    assert parsed.resolved_by == "regularity"
    assert parsed.order == order
    stamps = parsed.values.dt.strftime("%Y-%m-%d").tolist()
    assert stamps[0] == expected_first
    assert stamps[1] == "2024-01-02"


def test_fully_ambiguous_dates_default_to_day_first() -> None:
    parsed = parse_dates(pd.Series(["03/04/2024"]))
    assert parsed.ambiguous
    assert parsed.resolved_by == "default"
    assert parsed.values.iloc[0] == pd.Timestamp("2024-04-03")


def test_excel_cells_serials_and_yyyymmdd() -> None:
    raw = pd.Series([dt.datetime(2024, 1, 7, 10, 30), 45300, "20240108", "bad", None], dtype=object)
    parsed = parse_dates(raw)
    assert parsed.values.iloc[0] == pd.Timestamp("2024-01-07")
    assert parsed.values.iloc[1] == pd.Timestamp("2024-01-09")  # Excel serial day 45300
    assert parsed.values.iloc[2] == pd.Timestamp("2024-01-08")
    assert parsed.n_failed == 1
    assert parsed.failed_examples == ("bad",)


def test_numeric_date_column() -> None:
    parsed = parse_dates(pd.Series([45300, 20240105, 5]))
    assert parsed.values.iloc[0] == pd.Timestamp("2024-01-09")
    assert parsed.values.iloc[1] == pd.Timestamp("2024-01-05")
    assert pd.isna(parsed.values.iloc[2])
    assert parsed.n_failed == 1


def test_month_names() -> None:
    parsed = parse_dates(pd.Series(["5 Jan 2024", "6 Jan 2024"]))
    assert parsed.values.iloc[1] == pd.Timestamp("2024-01-06")


def test_many_distinct_timestamps_are_fast_and_correct() -> None:
    stamps = pd.date_range("2024-01-01", periods=50_000, freq="17min")
    texts = pd.Series(stamps.strftime("%d.%m.%Y %H:%M"))
    parsed = parse_dates(texts)
    assert parsed.n_failed == 0
    assert (parsed.values == stamps.normalize()).all()


def test_bools_depend_on_the_target_meaning() -> None:
    raw = pd.Series(["Yes", "no", "In stock", "out of stock", "maybe", None, 1, 0.0], dtype=object)
    stockout = parse_bools(raw, "stockout")
    assert stockout.values.tolist()[:4] == [True, False, False, True]
    assert stockout.values.tolist()[6:] == [True, False]
    assert stockout.n_failed == 1
    in_stock = parse_bools(raw, "in_stock")
    assert in_stock.values.tolist()[:4] == [True, False, True, False]


def test_strings_normalise_excel_float_codes() -> None:
    parsed = parse_strings(pd.Series([1001.0, "  P  2 ", 3, None], dtype=object))
    assert parsed.values.tolist()[:3] == ["1001", "P 2", "3"]
    assert pd.isna(parsed.values.iloc[3])


def test_date_like_share_ignores_bare_numbers() -> None:
    assert date_like_share(["2024-01-01", "x", 25000]) == 0.5
    assert date_like_share([25000, 31000]) == 0.0
