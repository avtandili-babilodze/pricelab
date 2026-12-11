"""Turn raw cell values from CSV and Excel files into typed columns.

Real retail exports are messy: `"1 299,50"` (a space for thousands, a comma for decimals),
`"05.01.2024"` (day first), `"in stock"`, Excel serial dates, product codes that Excel turned
into floats (`1001.0`). Each parser here takes a raw column (strings, numbers, datetimes or a
mix) and returns the typed values plus how many non-empty cells could not be read, so the
validation report can say exactly what happened.

Speed: retail tables repeat the same values over and over (a two-year daily table of 146,000
rows has only 730 distinct dates), so every parser works on the *distinct* values and maps the
result back. That keeps the slow, per-value work proportional to the number of distinct values.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

DateOrder = Literal["ymd", "dmy", "mdy"]

NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", "-", "--", "#n/a", "#value!", "?"}
)
"""Cell texts that mean "no value" (compared after stripping and lower-casing)."""

_MAX_EXAMPLES = 5
_NAT = np.datetime64("NaT", "ns")


@dataclass(frozen=True)
class ParsedColumn:
    """Typed values of one column and the cells that could not be read."""

    values: pd.Series
    n_failed: int = 0
    failed_examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedDates(ParsedColumn):
    """Parsed dates, plus how the day/month order was decided.

    `order` is the reading chosen for numeric dates ("dmy" for 05.01.2024 = 5 January).
    `ambiguous` is true when every date could be read both day-first and month-first (all days
    are 12 or less); `resolved_by` then says how the tie was broken.
    """

    order: DateOrder | None = None
    ambiguous: bool = False
    resolved_by: Literal["regularity", "default"] | None = None


# --------------------------------------------------------------------------- helpers


def is_blank(values: pd.Series) -> pd.Series:
    """True where a raw cell is empty: NaN/None/NaT or a text in `NA_TOKENS`."""
    missing = values.isna().to_numpy(copy=True)
    text_mask = np.array([isinstance(v, str) for v in values.to_numpy()], dtype=bool)
    if text_mask.any():
        texts = values[text_mask].astype("str").str.strip().str.lower()
        missing[np.flatnonzero(text_mask)] = texts.isin(NA_TOKENS).to_numpy()
    return pd.Series(missing, index=values.index)


def _map_unique(
    values: pd.Series, parse_unique: Callable[[np.ndarray], np.ndarray], dtype: str
) -> tuple[pd.Series, np.ndarray]:
    """Apply `parse_unique` to the distinct non-blank values and map the results back.

    Returns the parsed column (NaN/NaT where blank or unreadable) and a boolean mask of the
    cells that were non-blank but could not be read.
    """
    blank = is_blank(values)
    present = values[~blank]
    if present.empty:
        empty = pd.Series(np.nan, index=values.index, dtype=dtype)
        return empty, np.zeros(len(values), dtype=bool)
    codes, uniques = pd.factorize(present.astype(object), sort=False)
    parsed_uniques = parse_unique(np.asarray(uniques, dtype=object))
    parsed = pd.Series(np.nan, index=values.index, dtype=dtype)
    parsed.loc[present.index] = pd.Series(parsed_uniques).take(codes).to_numpy()
    failed = (~blank).to_numpy() & parsed.isna().to_numpy()
    return parsed, failed


def _examples(values: pd.Series, mask: np.ndarray) -> tuple[str, ...]:
    bad = pd.unique(values[mask].astype(str))[:_MAX_EXAMPLES]
    return tuple(str(v) for v in bad)


# --------------------------------------------------------------------------- numbers

_CURRENCY = re.compile(r"(?i)(gel|lari|usd|eur|rub|uah|try|\$|€|₾|£|₽|%)")
_THOUSANDS_SPACES = re.compile(r"[\s  ']")
_ACCOUNTING_NEGATIVE = re.compile(r"^\((.*)\)$")
_COMMA_DECIMAL = re.compile(r"^[-+]?\d*,\d{1,2}$|^[-+]?\d*,\d{4,}$|^[-+]?[\d.]*\.\d{3},\d+$")
_POINT_DECIMAL = re.compile(r"^[-+]?\d*\.\d{1,2}$|^[-+]?\d*\.\d{4,}$|^[-+]?[\d,]*,\d{3}\.\d+$")


def _decimal_separator(texts: pd.Series) -> str:
    """Decide whether a column writes decimals with "," or ".".

    Evidence comes only from unambiguous values: "12,5" or "1.299,50" mean a decimal comma;
    "12.5" or "1,299.50" mean a decimal point. "1,299" alone is ambiguous (one thousand or
    one point three) and is read with a decimal point, the more common reading for prices.
    """
    comma_votes = int(texts.str.match(_COMMA_DECIMAL).sum())
    point_votes = int(texts.str.match(_POINT_DECIMAL).sum())
    return "," if comma_votes > point_votes else "."


def _parse_number_texts(texts: np.ndarray) -> np.ndarray:
    series = pd.Series(texts, dtype="str").str.strip()
    series = series.str.replace(_ACCOUNTING_NEGATIVE, r"-\1", regex=True)
    series = series.str.replace(_CURRENCY, "", regex=True)
    series = series.str.replace(_THOUSANDS_SPACES, "", regex=True)
    if _decimal_separator(series) == ",":
        series = series.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        series = series.str.replace(",", "", regex=False)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _parse_number_uniques(uniques: np.ndarray) -> np.ndarray:
    out = np.full(len(uniques), np.nan)
    is_text = np.array([isinstance(v, str) for v in uniques], dtype=bool)
    is_number = np.array(
        [isinstance(v, int | float | np.integer | np.floating) for v in uniques], dtype=bool
    )
    is_number &= ~np.array([isinstance(v, bool | np.bool_) for v in uniques], dtype=bool)
    if is_number.any():
        out[is_number] = uniques[is_number].astype(float)
    if is_text.any():
        out[is_text] = _parse_number_texts(uniques[is_text])
    out[~np.isfinite(out)] = np.nan
    return out


def parse_numbers(values: pd.Series) -> ParsedColumn:
    """Parse a column of numbers written in any common style.

    Handles thousands separators (space, non-breaking space, apostrophe, or the "other"
    separator), decimal commas, currency signs and codes (GEL, ₾, $, ...), percent signs (the
    number is kept as written: "10%" -> 10.0) and accounting negatives "(12.50)". Infinity and
    unreadable text become NaN and are counted as failures.
    """
    if pd.api.types.is_bool_dtype(values):
        return ParsedColumn(values.astype(float))
    if pd.api.types.is_numeric_dtype(values):
        numbers = values.astype(float)
        bad = ~np.isfinite(numbers.to_numpy()) & numbers.notna().to_numpy()
        return ParsedColumn(numbers.where(~bad), int(bad.sum()), _examples(values, bad))
    parsed, failed = _map_unique(values, _parse_number_uniques, "float64")
    return ParsedColumn(parsed, int(failed.sum()), _examples(values, failed))


# --------------------------------------------------------------------------- booleans

_TRUE_WORDS = frozenset({"1", "1.0", "true", "t", "yes", "y", "да", "კი"})
_FALSE_WORDS = frozenset({"0", "0.0", "false", "f", "no", "n", "нет", "არა"})
_IN_STOCK_PHRASES = frozenset(
    {"in stock", "instock", "in_stock", "in-stock", "available", "в наличии"}
)
_OUT_OF_STOCK_PHRASES = frozenset(
    {
        "out of stock",
        "outofstock",
        "out_of_stock",
        "out-of-stock",
        "sold out",
        "soldout",
        "unavailable",
        "not available",
        "oos",
        "нет в наличии",
    }
)

BoolMeaning = Literal["truth", "in_stock", "stockout"]
"""What `True` means for the target column. Generic words (yes/no, 1/0) keep their truth value
for every target; stock phrases ("in stock", "sold out") depend on it: "out of stock" is True
for a `stockout` column and False for an `in_stock` column."""


def _bool_lookup(meaning: BoolMeaning) -> dict[str, bool]:
    lookup = dict.fromkeys(_TRUE_WORDS, True) | dict.fromkeys(_FALSE_WORDS, False)
    if meaning != "truth":
        available = meaning == "in_stock"
        lookup |= dict.fromkeys(_IN_STOCK_PHRASES, available)
        lookup |= dict.fromkeys(_OUT_OF_STOCK_PHRASES, not available)
    return lookup


def bool_like_share(values: pd.Series) -> tuple[float, float]:
    """(share of yes/no-style values, share of stock phrases) among the non-blank cells."""
    texts = values[~is_blank(values)].astype(str).str.strip().str.lower()
    if texts.empty:
        return 0.0, 0.0
    words = float(texts.isin(_TRUE_WORDS | _FALSE_WORDS).mean())
    phrases = float(texts.isin(_IN_STOCK_PHRASES | _OUT_OF_STOCK_PHRASES).mean())
    return words, phrases


def _is_flag_number(value: object) -> bool:
    """True for booleans and for the numbers 0 and 1 (as Excel stores a checkbox column)."""
    if isinstance(value, bool | np.bool_):
        return True
    return isinstance(value, int | float | np.integer | np.floating) and value in (0, 1)


def parse_bools(values: pd.Series, meaning: BoolMeaning = "truth") -> ParsedColumn:
    """Parse yes/no, true/false, 1/0 and stock phrases ("in stock", "out of stock").

    The result has dtype object with True, False or NaN (blank or unreadable), so the caller
    decides how to fill gaps.
    """
    if pd.api.types.is_bool_dtype(values):
        return ParsedColumn(values.astype(object))
    lookup = _bool_lookup(meaning)

    def parse_unique(uniques: np.ndarray) -> np.ndarray:
        out = np.full(len(uniques), np.nan, dtype=object)
        for i, value in enumerate(uniques):  # distinct values only: a handful
            if _is_flag_number(value):
                out[i] = bool(value)
            elif isinstance(value, str):
                found = lookup.get(value.strip().lower())
                out[i] = np.nan if found is None else found
        return out

    parsed, failed = _map_unique(values, parse_unique, "object")
    return ParsedColumn(parsed, int(failed.sum()), _examples(values, failed))


# --------------------------------------------------------------------------- strings


def parse_strings(values: pd.Series) -> ParsedColumn:
    """Identifiers and labels as clean strings.

    Whole numbers lose a spurious ".0" (Excel stores product code 1001 as the float 1001.0), so
    the same product gets the same id whether it came from a CSV or an Excel file.
    """

    def to_text(uniques: np.ndarray) -> np.ndarray:
        out = np.empty(len(uniques), dtype=object)
        for i, value in enumerate(uniques):
            if isinstance(value, float | np.floating) and float(value).is_integer():
                out[i] = str(int(value))
            elif isinstance(value, dt.datetime | pd.Timestamp):
                out[i] = pd.Timestamp(value).isoformat()
            else:
                out[i] = " ".join(str(value).split())
        return out

    parsed, _ = _map_unique(values, to_text, "object")
    return ParsedColumn(parsed.astype("str"))


# --------------------------------------------------------------------------- dates

_EXCEL_EPOCH = pd.Timestamp("1899-12-30")
_EXCEL_SERIAL_RANGE = (20_000, 80_000)  # 1954-10-03 .. 2119-01-10
_YYYYMMDD_RANGE = (19_000_101, 21_001_231)
_ISO_LIKE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}([ T].*)?$")
_TIME_SUFFIXES = ("", " %H:%M", " %H:%M:%S")
_TEXT_MONTH_FORMATS = (
    "%d %b %Y",
    "%d %B %Y",
    "%d-%b-%Y",
    "%d-%b-%y",
    "%b %d %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%Y%m%d",
)


def _numeric_date_formats() -> dict[str, DateOrder]:
    formats: dict[str, DateOrder] = {}
    for sep in ("-", ".", "/"):
        for time in _TIME_SUFFIXES:
            formats[f"%Y{sep}%m{sep}%d{time}"] = "ymd"
            for year in ("%Y", "%y"):
                formats[f"%d{sep}%m{sep}{year}{time}"] = "dmy"
                formats[f"%m{sep}%d{sep}{year}{time}"] = "mdy"
    return formats


_NUMERIC_DATE_FORMATS = _numeric_date_formats()


def _regularity(stamps: pd.DatetimeIndex) -> float:
    """Share of steps between consecutive distinct dates that equal the most common step.

    A daily or weekly series read with the right day/month order has one dominant step
    (1 or 7 days); read the wrong way round, the same dates scatter across the year.
    """
    days = np.unique(stamps.dropna().normalize().asi8)
    if len(days) < 3:
        return 0.0
    steps = np.diff(days)
    _, counts = np.unique(steps, return_counts=True)
    return float(counts.max() / len(steps))


def _strip_timezone(stamps: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return stamps.tz_localize(None) if stamps.tz is not None else stamps


def _to_datetime(texts: pd.Series, fmt: str) -> pd.DatetimeIndex:
    stamps = pd.to_datetime(texts, format=fmt, errors="coerce")
    return _strip_timezone(pd.DatetimeIndex(stamps))


@dataclass(frozen=True)
class _TextDates:
    stamps: pd.DatetimeIndex
    order: DateOrder | None
    ambiguous: bool
    resolved_by: Literal["regularity", "default"] | None


_FORMAT_SAMPLE = 2_000


def _best_formats(texts: pd.Series, formats: Iterable[str]) -> list[tuple[str, int]]:
    """The formats that read the most values of `texts`, with that count (ties kept)."""
    counts = [(fmt, int(_to_datetime(texts, fmt).notna().sum())) for fmt in formats]
    best = max(count for _, count in counts)
    return [(fmt, count) for fmt, count in counts if count == best and best > 0]


def _parse_date_texts(texts: pd.Series) -> _TextDates:
    """Choose the format that reads the most distinct values; break day/month ties.

    ISO dates (2024-01-05, optionally with a time) are read first and never re-ordered.
    For the rest, every candidate format is tried (on an evenly spread sample of at most 2,000
    distinct values; the tied winners are then re-scored on all of them). When a day-first and
    a month-first format read equally many values (every day number is 12 or less), the order
    whose dates form the more regular sequence wins; if that is a tie too, day-first wins
    (the convention in Georgia and most of Europe) and the result is flagged as ambiguous.
    """
    values = np.full(len(texts), _NAT, dtype="M8[ns]")
    iso_mask = texts.str.match(_ISO_LIKE).to_numpy(dtype=bool)
    if iso_mask.any():
        values[iso_mask] = _to_datetime(texts[iso_mask], "ISO8601").to_numpy()
    rest = ~iso_mask
    if not rest.any():
        return _TextDates(pd.DatetimeIndex(values), "ymd", False, None)

    rest_texts = texts[rest].reset_index(drop=True)
    sample = rest_texts
    if len(rest_texts) > _FORMAT_SAMPLE:
        positions = np.linspace(0, len(rest_texts) - 1, _FORMAT_SAMPLE).astype(int)
        sample = rest_texts.iloc[np.unique(positions)]
    all_formats = [*_NUMERIC_DATE_FORMATS, *_TEXT_MONTH_FORMATS]
    finalists = [fmt for fmt, _ in _best_formats(sample, all_formats)]
    if not finalists:
        return _TextDates(pd.DatetimeIndex(values), None, False, None)
    winners = [fmt for fmt, _ in _best_formats(rest_texts, finalists)] or finalists[:1]

    orders = {_NUMERIC_DATE_FORMATS.get(fmt) for fmt in winners}
    ambiguous = {"dmy", "mdy"} <= orders
    resolved_by: Literal["regularity", "default"] | None = None
    chosen = winners[0]
    if ambiguous:
        dmy = next(f for f in winners if _NUMERIC_DATE_FORMATS.get(f) == "dmy")
        mdy = next(f for f in winners if _NUMERIC_DATE_FORMATS.get(f) == "mdy")
        reg_dmy = _regularity(_to_datetime(rest_texts, dmy))
        reg_mdy = _regularity(_to_datetime(rest_texts, mdy))
        if reg_dmy == reg_mdy:
            chosen, resolved_by = dmy, "default"
        else:
            chosen, resolved_by = (dmy if reg_dmy > reg_mdy else mdy), "regularity"
    values[rest] = _to_datetime(rest_texts, chosen).to_numpy()
    order = _NUMERIC_DATE_FORMATS.get(chosen)
    return _TextDates(pd.DatetimeIndex(values), order, ambiguous, resolved_by)


def _numbers_to_dates(numbers: np.ndarray) -> np.ndarray:
    """Excel serial day numbers and yyyymmdd integers to datetime64 (NaT otherwise)."""
    out = np.full(len(numbers), _NAT, dtype="M8[ns]")
    whole = np.isfinite(numbers) & (np.mod(numbers, 1) == 0)
    serial = whole & (numbers >= _EXCEL_SERIAL_RANGE[0]) & (numbers <= _EXCEL_SERIAL_RANGE[1])
    out[serial] = (_EXCEL_EPOCH + pd.to_timedelta(numbers[serial], unit="D")).to_numpy()
    ymd = whole & (numbers >= _YYYYMMDD_RANGE[0]) & (numbers <= _YYYYMMDD_RANGE[1])
    if ymd.any():
        texts = pd.Series(numbers[ymd].astype(np.int64).astype(str))
        out[ymd] = pd.to_datetime(texts, format="%Y%m%d", errors="coerce").to_numpy()
    return out


def parse_dates(values: pd.Series) -> ParsedDates:
    """Parse a date column into midnight `datetime64[ns]` values.

    Accepts datetime cells (Excel), ISO text, numeric dates in any day/month/year order with
    "-", "." or "/" (optionally followed by a time), month names ("5 Jan 2024"), yyyymmdd
    numbers and Excel serial day numbers. Times are dropped: a timestamp becomes its day, so
    several price checks on one day become duplicates of the same (date, ...) key, which the
    validation step then combines.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        stamps = _strip_timezone(pd.DatetimeIndex(values))
        return ParsedDates(
            pd.Series(stamps.normalize().as_unit("ns"), index=values.index), order="ymd"
        )
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        numbers = values.to_numpy(dtype=float)
        stamps = pd.Series(_numbers_to_dates(numbers), index=values.index)
        failed = values.notna().to_numpy() & stamps.isna().to_numpy()
        return ParsedDates(stamps, int(failed.sum()), _examples(values, failed))

    blank = is_blank(values)
    present = values[~blank]
    result = np.full(len(values), _NAT, dtype="M8[ns]")
    text_info = _TextDates(pd.DatetimeIndex([]), None, False, None)
    if not present.empty:
        codes, uniques = pd.factorize(present.astype(object), sort=False)
        uniques = np.asarray(uniques, dtype=object)
        parsed = np.full(len(uniques), _NAT, dtype="M8[ns]")
        is_stamp = np.array(
            [isinstance(v, dt.date | pd.Timestamp | np.datetime64) for v in uniques], dtype=bool
        )
        is_text = np.array([isinstance(v, str) for v in uniques], dtype=bool)
        is_num = ~is_stamp & ~is_text
        if is_stamp.any():
            stamps = pd.DatetimeIndex(pd.to_datetime(list(uniques[is_stamp]), errors="coerce"))
            parsed[is_stamp] = _strip_timezone(stamps).to_numpy()
        if is_num.any():
            numbers = pd.to_numeric(pd.Series(uniques[is_num]), errors="coerce").to_numpy(float)
            parsed[is_num] = _numbers_to_dates(numbers)
        if is_text.any():
            texts = pd.Series(uniques[is_text], dtype="str").str.strip()
            text_info = _parse_date_texts(texts)
            parsed[is_text] = text_info.stamps.to_numpy()
        result[np.flatnonzero(~blank.to_numpy())] = parsed[codes]
    stamps = pd.Series(pd.DatetimeIndex(result).normalize(), index=values.index)
    failed = (~blank).to_numpy() & stamps.isna().to_numpy()
    return ParsedDates(
        stamps,
        int(failed.sum()),
        _examples(values, failed),
        order=text_info.order,
        ambiguous=text_info.ambiguous,
        resolved_by=text_info.resolved_by,
    )


def date_like_share(values: Iterable[object]) -> float:
    """Share of non-blank values that read as dates *as text or date cells* (not bare numbers).

    Used as a content hint for column mapping: bare numbers are excluded, because a price
    column of 25,000 would otherwise look like Excel serial dates.
    """
    series = pd.Series(list(values), dtype=object)
    series = series[~is_blank(series)]
    series = series[[not isinstance(v, int | float | np.integer | np.floating) for v in series]]
    if series.empty:
        return 0.0
    parsed = parse_dates(series.reset_index(drop=True))
    return float(parsed.values.notna().mean())
