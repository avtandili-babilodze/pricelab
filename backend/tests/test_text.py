"""The message-text helpers: numbers, plurals, articles, money and dates."""

from __future__ import annotations

import datetime as dt

import pytest

from pricelab.text import (
    article,
    count,
    count_has,
    count_is,
    day,
    money,
    money_range,
    number,
    of_total,
    percent,
    plural,
)


@pytest.mark.parametrize(
    ("value", "decimals", "expected"),
    [
        (11200, None, "11,200"),
        (0.5, None, "0.5"),
        (1.50, None, "1.5"),
        (1234.567, None, "1,234.57"),
        (-0.001, None, "0"),
        (1450, 2, "1,450.00"),
    ],
)
def test_number(value: float, decimals: int | None, expected: str) -> None:
    assert number(value, decimals) == expected


@pytest.mark.parametrize(
    ("word", "n", "expected"),
    [
        ("week", 1, "week"),
        ("week", 4, "weeks"),
        ("category", 2, "categories"),
        ("day", 3, "days"),
        ("box", 2, "boxes"),
        ("product-day", 11200, "product-days"),
    ],
)
def test_plural(word: str, n: int, expected: str) -> None:
    assert plural(word, n) == expected


def test_counts_agree_with_their_verbs() -> None:
    assert count(11200, "product-day") == "11,200 product-days"
    assert count(1, "week") == "1 week"
    assert count_has(1, "row") == "1 row has"
    assert count_has(3, "row") == "3 rows have"
    assert count_is(1, "product") == "1 product is"
    assert of_total(1, 30, "product") == "1 of 30 products"


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("8-week test window", "an 8-week test window"),
        ("4-week test window", "a 4-week test window"),
        ("11-day gap", "an 11-day gap"),
        ("18-month history", "an 18-month history"),
        ("110-day history", "a 110-day history"),
        ("elasticity", "an elasticity"),
        ("unit cost", "a unit cost"),
        ("hour", "an hour"),
        ("price", "a price"),
    ],
)
def test_article(phrase: str, expected: str) -> None:
    assert article(phrase) == expected


def test_percent_never_rounds_a_small_share_to_zero() -> None:
    assert percent(0.124) == "12%"
    assert percent(0.0042) == "0.4%"
    assert percent(0.0) == "0%"


def test_money_carries_its_unit() -> None:
    assert money(1450, "currency", "GEL") == "₾1,450.00"
    assert money(-12.5, "currency", "GEL") == "-₾12.50"
    assert money(1450, "currency", "CHF") == "1,450.00 CHF"
    assert money(1450, "currency", None) == "1,450.00"
    assert money(0.8, "share_of_list_price") == "0.80 of the list price"
    assert money_range(1475, 2470, "currency", "GEL") == "₾1,475.00 to ₾2,470.00"
    assert money_range(0.6, 1.0, "share_of_list_price") == "0.60 to 1.00 of the list price"


def test_day() -> None:
    assert day(dt.date(2025, 10, 8)) == "8 Oct 2025"
    assert day(dt.datetime(2025, 1, 31, 12)) == "31 Jan 2025"
