"""Helpers for the plain-English text in notices, errors and notes.

Every message a person reads goes through these, so numbers, plurals, money and dates look the
same everywhere: "11,200 product-days" (not "11200"), "1 week" and "4 weeks" (not "4 week(s)"),
"₾1,450.00" or "0.80 of the list price" (not a bare "1,450.00"), "8 Oct 2025" (not "2025-10-08"),
"20% off" (not "depth 0.2"), "columns a, b and c" (not "column(s) a, b, c").
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable

from pricelab.schema import Dataset, PriceUnit

CURRENCY_SIGNS = {"GEL": "₾", "USD": "$", "EUR": "€", "GBP": "£"}
"""Currencies written with a sign in front; any other code is written after the number."""

_IRREGULAR_PLURALS = {"day": "days", "category": "categories", "this": "these", "has": "have"}


def number(value: float, decimals: int | None = None) -> str:
    """A number with thousands separators: 11200 -> "11,200", 0.5 -> "0.5".

    With `decimals=None`, whole numbers get no decimals and others get up to two, with trailing
    zeros dropped (1.50 -> "1.5"). With a fixed `decimals`, exactly that many are shown.
    """
    if not math.isfinite(value):
        return str(value)
    if decimals is not None:
        return f"{value:,.{decimals}f}"
    if float(value).is_integer():
        return f"{value:,.0f}"
    text = f"{value:,.2f}".rstrip("0").rstrip(".")
    return text if text not in {"-0", ""} else "0"


def plural(word: str, n: float) -> str:
    """`word` in the singular for n == 1, the plural otherwise ("week" -> "weeks")."""
    if n == 1:
        return word
    if word in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[word]
    if word.endswith("y") and word[-2:-1] not in set("aeiou"):
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "ch", "sh")):
        return word + "es"
    return word + "s"


def count(n: float, word: str, plural_form: str | None = None) -> str:
    """ "1 week", "4 weeks", "11,200 product-days"."""
    form = word if n == 1 else (plural_form or plural(word, n))
    return f"{number(n)} {form}"


def count_is(n: float, word: str, plural_form: str | None = None) -> str:
    """A count with a matching verb: "1 row is", "3 rows are"."""
    return f"{count(n, word, plural_form)} {'is' if n == 1 else 'are'}"


def count_has(n: float, word: str, plural_form: str | None = None) -> str:
    """A count with a matching verb: "1 row has", "3 rows have"."""
    return f"{count(n, word, plural_form)} {'has' if n == 1 else 'have'}"


def of_total(part: float, total: float, word: str, plural_form: str | None = None) -> str:
    """ "1 of 30 products", "12 of 12 products": the noun agrees with the total."""
    return f"{number(part)} of {count(total, word, plural_form)}"


def article(phrase: str) -> str:
    """ "a" or "an" before `phrase`, by sound for the common cases, numbers included.

    "an 8-week", "an 11-day", "an 18-month", "a 4-week", "an hour", "a unit", "an elasticity".
    """
    head = phrase.lstrip().lower()
    if not head:
        return "a"
    digits = ""
    for ch in head:
        if ch.isdigit():
            digits += ch
        elif ch == "," and digits:
            continue
        else:
            break
    if digits:
        # Spoken numbers starting with a vowel sound: 8, 11, 18, 80-89, 800-899, 8000-8999...
        an = digits[0] == "8" or (len(digits) in {2, 5, 8} and digits[:2] in {"11", "18"})
        return f"{'an' if an else 'a'} {phrase}"
    if head.startswith(("uni", "use", "usu", "eu", "one", "once")):
        return f"a {phrase}"
    if head.startswith(("hour", "honest", "honour", "heir")):
        return f"an {phrase}"
    return f"{'an' if head[0] in 'aeiou' else 'a'} {phrase}"


def percent(share: float, decimals: int = 0) -> str:
    """A share as a percentage: 0.124 -> "12%"; 0.0042 -> "0.4%" (never "0%" for a non-zero
    share that rounds to zero)."""
    value = 100.0 * share
    text = f"{value:,.{decimals}f}%"
    if decimals == 0 and share != 0 and round(value) == 0:
        text = f"{value:,.1f}%"
    return text


def money(value: float, price_unit: PriceUnit = "currency", currency: str | None = None) -> str:
    """A price or cost with its unit.

    - currency with a sign: "₾1,450.00", "-₾12.50";
    - other currency codes: "1,450.00 CHF";
    - unknown currency: "1,450.00";
    - shares of the list price (the real sample): "0.80 of the list price".
    """
    if price_unit == "share_of_list_price":
        return f"{value:,.2f} of the list price"
    text = f"{abs(value):,.2f}"
    sign = "-" if value < 0 else ""
    if currency is None:
        return f"{sign}{text}"
    if currency in CURRENCY_SIGNS:
        return f"{sign}{CURRENCY_SIGNS[currency]}{text}"
    return f"{sign}{text} {currency}"


def dataset_money(dataset: Dataset, value: float) -> str:
    """`money` in the dataset's own price unit and currency."""
    return money(value, dataset.price_unit, dataset.currency)


def money_range(
    lo: float, hi: float, price_unit: PriceUnit = "currency", currency: str | None = None
) -> str:
    """ "₾1,475.00 to ₾2,470.00", "0.60 to 1.00 of the list price"."""
    if price_unit == "share_of_list_price":
        return f"{lo:,.2f} to {hi:,.2f} of the list price"
    return f"{money(lo, price_unit, currency)} to {money(hi, price_unit, currency)}"


def day(value: dt.date | dt.datetime) -> str:
    """A date the way people write it: "8 Oct 2025"."""
    return f"{value.day} {value:%b %Y}"


_PLURAL_VERBS = {"is": "are", "was": "were", "has": "have", "does": "do"}


def verb(n: float, singular: str) -> str:
    """The verb form that agrees with a count of n: verb(1, "is") -> "is", verb(3, "is") ->
    "are"; also "has"/"have", "was"/"were", "sells"/"sell", "matches"/"match"."""
    if n == 1:
        return singular
    if singular in _PLURAL_VERBS:
        return _PLURAL_VERBS[singular]
    if singular.endswith(("sses", "shes", "ches", "xes", "oes")):
        return singular[:-2]
    if singular.endswith("ies"):
        return singular[:-3] + "y"
    if singular.endswith("s") and not singular.endswith("ss"):
        return singular[:-1]
    return singular


def count_range(lo: float, hi: float, word: str, plural_form: str | None = None) -> str:
    """ "1 to 2 weeks", "3 to 5 days"; a plain count when lo == hi ("1 week")."""
    if lo == hi:
        return count(lo, word, plural_form)
    return f"{number(lo)} to {number(hi)} {plural_form or plural(word, 2)}"


def listing(items: Iterable[object], conjunction: str = "and") -> str:
    """Items joined the way a sentence lists them: "a", "a and b", "a, b and c"."""
    words = [str(item) for item in items]
    if len(words) <= 1:
        return words[0] if words else ""
    return f"{', '.join(words[:-1])} {conjunction} {words[-1]}"


def day_range(start: dt.date | dt.datetime, end: dt.date | dt.datetime) -> str:
    """A span of dates, sharing what the two ends share: "8 to 14 Oct 2025", "28 Sep to 4 Oct
    2025", "29 Dec 2025 to 4 Jan 2026"; a single day when they are the same day."""
    if (start.year, start.month, start.day) == (end.year, end.month, end.day):
        return day(start)
    if start.year != end.year:
        return f"{day(start)} to {day(end)}"
    if start.month != end.month:
        return f"{start.day} {start:%b} to {day(end)}"
    return f"{start.day} to {day(end)}"


def moment(value: dt.datetime) -> str:
    """A point in time in UTC: "8 Oct 2025, 14:05 UTC" (a naive time is taken as UTC)."""
    if value.tzinfo is not None:
        value = value.astimezone(dt.UTC)
    return f"{day(value)}, {value:%H:%M} UTC"


def percent_off(depth: float, decimals: int = 0) -> str:
    """A discount depth (a share of the list price taken off) in words: 0.2 -> "20% off".

    For a price given as a share of the list price, pass `1 - share` (0.8 -> "20% off").
    """
    return f"{percent(depth, decimals)} off"


def points(difference: float, decimals: int = 1) -> str:
    """A difference between two shares in percentage points: 0.031 -> "3.1 percentage points"."""
    value = 100.0 * difference
    unit = "percentage point" if round(abs(value), decimals) == 1 else "percentage points"
    return f"{value:,.{decimals}f} {unit}"
