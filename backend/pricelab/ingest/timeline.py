"""Frequency detection and the time-structure checks of the sales table.

**Frequency.** For every product, sort its distinct dates and take the steps between neighbours
(in days). Pool the steps of all products; the most common step is the data's period:
1 day -> daily, 7 days -> weekly, anything else -> irregular. The mode is robust to gaps: a
daily series with missing days still has step 1 far more often than any other step.

**Gaps** matter because the models use lagged and rolling features (yesterday's price, the
last 7 days' sales): across a gap, "the previous row" is not the previous period. Two kinds
are reported: dates missing for every product (shop closed, or an export problem) and periods
missing inside one product's own date range.

**Too little data**: a product with a short history has a noisy fixed effect and almost no
price variation of its own; hierarchical models lean on its category instead.

**Mixed frequency**: weekly rows inside daily data look like 7-day totals sold in one day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricelab.ingest.issues import IssueLog, plural
from pricelab.schema import Frequency

MIN_PERIODS: dict[Frequency, int] = {"daily": 30, "weekly": 12, "irregular": 12}
"""Fewer periods than this per product is reported as 'too little data' (info)."""

_STEP_DAYS: dict[Frequency, int] = {"daily": 1, "weekly": 7}
_PERIOD_WORD: dict[Frequency, str] = {"daily": "day", "weekly": "week", "irregular": "period"}
_DAY_NS = 86_400 * 10**9


def _product_steps(sales: pd.DataFrame) -> pd.DataFrame:
    """Distinct (product, date) pairs with the step in days to the product's previous date."""
    pairs = sales[["product_id", "date"]].drop_duplicates().sort_values(["product_id", "date"])
    day = pairs["date"].to_numpy(dtype="datetime64[ns]").astype(np.int64) // _DAY_NS
    same_product = pairs["product_id"].to_numpy()[1:] == pairs["product_id"].to_numpy()[:-1]
    steps = np.full(len(pairs), -1, dtype=np.int64)
    steps[1:] = np.where(same_product, np.diff(day), -1)
    return pairs.assign(step=steps)


def detect_frequency(sales: pd.DataFrame) -> tuple[Frequency, int | None]:
    """The data's frequency and its most common step in days (None with fewer than 2 dates)."""
    steps = _product_steps(sales)["step"]
    steps = steps[steps > 0]
    if steps.empty:
        all_days = np.sort(sales["date"].drop_duplicates().to_numpy())
        if len(all_days) < 2:
            return "irregular", None
        steps = pd.Series(np.diff(all_days).astype("timedelta64[D]").astype(np.int64))
    mode = int(steps.value_counts().idxmax())
    frequency: Frequency = "daily" if mode == 1 else "weekly" if mode == 7 else "irregular"
    return frequency, mode


def check_frequency(sales: pd.DataFrame, log: IssueLog) -> Frequency:
    """Detect the frequency and report irregular or mixed frequencies."""
    frequency, mode = detect_frequency(sales)
    if frequency == "irregular" and mode is not None:
        log.add(
            "warning",
            "other",
            "own_sales",
            f"Dates are irregular (the most common step between dates is {plural(mode, 'day')})."
            " The models assume daily or weekly data, so seasonality and lag features may be "
            "off.",
            column="date",
        )
    if frequency in _STEP_DAYS:
        _check_mixed_frequency(sales, frequency, log)
    return frequency


def _check_mixed_frequency(sales: pd.DataFrame, frequency: Frequency, log: IssueLog) -> None:
    steps = _product_steps(sales)
    steps = steps[steps["step"] > 0]
    weekly_like = (steps["step"] % 7 == 0).groupby(steps["product_id"]).agg(["all", "size"])
    enough = weekly_like["size"] >= 3
    if frequency == "daily":
        odd = weekly_like.index[enough & weekly_like["all"]]
        message = (
            "{n} have weekly rows in otherwise daily data. Their weekly totals look like daily "
            "sales: product effects absorb the level, but day-of-week effects and lags are wrong "
            "for them. Consider importing them separately."
        )
    else:
        odd = weekly_like.index[enough & ~weekly_like["all"]]
        message = (
            "{n} have steps that are not whole weeks in otherwise weekly data; their periods "
            "do not line up with the other products' weeks."
        )
    if len(odd):
        log.add(
            "warning",
            "mixed_frequency",
            "own_sales",
            message.format(n=plural(len(odd), "product")),
            count=len(odd),
            column="date",
            examples=list(odd[:5]),
        )


def check_gaps(sales: pd.DataFrame, frequency: Frequency, log: IssueLog) -> None:
    """Report dates missing for every product, and periods missing inside a product's range."""
    if frequency not in _STEP_DAYS:
        return
    step = _STEP_DAYS[frequency]
    word = _PERIOD_WORD[frequency]
    days = np.unique(sales["date"].to_numpy(dtype="datetime64[ns]").astype(np.int64) // _DAY_NS)
    offsets = days - days[0]
    aligned = bool(np.all(offsets % step == 0))
    global_missing = np.array([], dtype=np.int64)
    if aligned:
        expected = np.arange(days[0], days[-1] + 1, step)
        global_missing = np.setdiff1d(expected, days)
    if len(global_missing):
        dates = [str(np.datetime64(int(d), "D")) for d in global_missing]
        log.add(
            "warning",
            "date_gaps",
            "own_sales",
            f"{plural(len(dates), word)} have no sales rows for any product "
            f"({', '.join(dates[:3])}{', ...' if len(dates) > 3 else ''}). If the shop was "
            "closed, that is fine; otherwise rows are missing from the export.",
            count=len(dates),
            column="date",
            examples=dates,
        )

    per_product = sales.groupby("product_id")["date"].agg(["min", "max", "nunique"])
    first = per_product["min"].to_numpy(dtype="datetime64[ns]").astype(np.int64) // _DAY_NS
    last = per_product["max"].to_numpy(dtype="datetime64[ns]").astype(np.int64) // _DAY_NS
    expected_n = (last - first) // step + 1
    closed = np.searchsorted(global_missing, last, "right") - np.searchsorted(
        global_missing, first, "left"
    )
    missing = np.clip(expected_n - closed - per_product["nunique"].to_numpy(), 0, None)
    if missing.sum() > 0:
        order = np.argsort(-missing, kind="stable")
        worst = [
            f"{per_product.index[i]}: {plural(int(missing[i]), word)}"
            for i in order[:5]
            if missing[i] > 0
        ]
        n_products = int((missing > 0).sum())
        total = int(missing.sum())
        log.add(
            "warning",
            "date_gaps",
            "own_sales",
            f"{plural(total, f'product-{word}')} are missing inside the products' own date "
            f"ranges ({plural(n_products, 'product')}). Nothing is filled in. If your export "
            "leaves out periods with zero sales, add them with units_sold = 0: otherwise demand "
            "looks higher than it is, and lag features skip the gap.",
            count=total,
            column="date",
            examples=worst,
        )


def check_history_length(sales: pd.DataFrame, frequency: Frequency, log: IssueLog) -> None:
    minimum = MIN_PERIODS[frequency]
    periods = sales.groupby("product_id")["date"].nunique()
    short = periods[periods < minimum].sort_values()
    if len(short):
        word = _PERIOD_WORD[frequency]
        log.add(
            "info",
            "too_little_data",
            "own_sales",
            f"{plural(len(short), 'product')} have fewer than {plural(minimum, word)} of sales; "
            "their estimates lean on their category.",
            count=len(short),
            examples=list(short.index[:5]),
        )


def check_time_structure(sales: pd.DataFrame, log: IssueLog) -> Frequency:
    """Frequency, gaps and history length of a cleaned sales table (at least two dates)."""
    frequency = check_frequency(sales, log)
    check_gaps(sales, frequency, log)
    check_history_length(sales, frequency, log)
    return frequency
