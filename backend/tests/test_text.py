"""The message-text helpers: numbers, plurals, articles, money and dates."""

from __future__ import annotations

import datetime as dt

import pytest

from pricelab.text import (
    article,
    count,
    count_has,
    count_is,
    count_range,
    day,
    day_range,
    listing,
    moment,
    money,
    money_range,
    number,
    of_total,
    percent,
    percent_off,
    plural,
    points,
    verb,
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


@pytest.mark.parametrize(
    ("n", "singular", "expected"),
    [
        (1, "is", "is"),
        (30, "is", "are"),
        (2, "has", "have"),
        (2, "was", "were"),
        (2, "sells", "sell"),
        (2, "matches", "match"),
        (2, "carries", "carry"),
        (2, "can", "can"),
    ],
)
def test_verb_agrees_with_the_count(n: int, singular: str, expected: str) -> None:
    assert verb(n, singular) == expected
    assert f"{of_total(1, 30, 'product')} {verb(1, 'is')}" == "1 of 30 products is"


def test_count_range_and_listing() -> None:
    assert count_range(1, 2, "week") == "1 to 2 weeks"
    assert count_range(1, 1, "week") == "1 week"
    assert count_range(1000, 2500, "row") == "1,000 to 2,500 rows"
    assert listing([]) == ""
    assert listing(["price"]) == "price"
    assert listing(["price", "cost"]) == "price and cost"
    assert listing(["a", "b", "c"], "or") == "a, b or c"


def test_day_range_shares_what_the_ends_share() -> None:
    assert day_range(dt.date(2025, 10, 8), dt.date(2025, 10, 8)) == "8 Oct 2025"
    assert day_range(dt.date(2025, 10, 8), dt.date(2025, 10, 14)) == "8 to 14 Oct 2025"
    assert day_range(dt.date(2025, 9, 28), dt.date(2025, 10, 4)) == "28 Sep to 4 Oct 2025"
    assert day_range(dt.date(2025, 12, 29), dt.date(2026, 1, 4)) == "29 Dec 2025 to 4 Jan 2026"


def test_moment_is_in_utc() -> None:
    tbilisi = dt.timezone(dt.timedelta(hours=4))
    assert moment(dt.datetime(2025, 10, 8, 18, 5, tzinfo=tbilisi)) == "8 Oct 2025, 14:05 UTC"
    assert moment(dt.datetime(2025, 10, 8, 14, 5)) == "8 Oct 2025, 14:05 UTC"


def test_discounts_and_percentage_points() -> None:
    assert percent_off(0.2) == "20% off"
    assert percent_off(1 - 0.8) == "20% off"
    assert points(0.031) == "3.1 percentage points"
    assert points(0.01) == "1.0 percentage point"
