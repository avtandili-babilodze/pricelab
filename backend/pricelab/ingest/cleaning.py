"""Typing mapped columns and cleaning each table, recording every fix in an `IssueLog`.

The same cleaning functions serve two purposes: at import time they repair the data and say
what they did; on an existing dataset (`quality_report`) they run on a copy, find nothing to
repair, and only the descriptive checks (gaps, short histories, ...) remain.

Why each rule matters statistically:

- **Duplicate rows** double-count sales: a duplicated day looks like twice the demand at that
  price, which biases the demand level and, if duplicates cluster at certain prices, the
  elasticity.
- **Non-positive prices** make log(price) undefined; such rows cannot enter a log-price model.
- **price > original_price** gives a negative discount depth 1 - price/original, which the
  discount features cannot mean; it is almost always a data-entry or column-mapping error.
- **Opening vs closing stock**: the stockout flag (sales limited by stock) is the censoring
  indicator of the stockout-corrected model M2. With closing stock mistaken for opening stock,
  the flag fires on the wrong days and the correction adds noise instead of removing bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricelab.ingest.issues import IssueLog, Severity, format_value, it_is, row_examples
from pricelab.ingest.mapping import normalise_name
from pricelab.ingest.parsing import (
    BoolMeaning,
    ParsedColumn,
    ParsedDates,
    is_blank,
    parse_bools,
    parse_dates,
    parse_numbers,
    parse_strings,
)
from pricelab.retail_calendar import EVENTS
from pricelab.schema import (
    CALENDAR,
    COMPETITOR_PRICES,
    OWN_SALES,
    PRODUCTS,
    ColumnSpec,
    IssueCode,
    TableName,
    TableSpec,
)
from pricelab.text import count, count_has, count_is, percent, verb

UNCATEGORISED = "Uncategorised"
DEFAULT_CATEGORY = "all"

END_OF_PERIOD_STOCK_SHARE = 0.2
"""If more than this share of rows sold more than the stock, the stock is closing stock."""

UNDERDISPERSION_RATIO = 0.7
"""Counts have variance >= mean. If the median per-product variance/mean of units sold is below
this, the units are probably a larger unit (kg, packs, thousands) and count models will fail."""

FINE_GRAIN_SHARE = 0.5
"""If more than this share of sales rows share their (date, product) with another row, the file
is at a finer grain (per store or per sale) and every row is a real part of the total."""

PRICE_TOLERANCE = 1e-4
"""A price at most 0.01% above the list price is rounding (prices rounded to cents, list prices
not), not a negative discount: it is clipped silently instead of reported."""
_KEY_EXAMPLE = ("date", "product_id")


# --------------------------------------------------------------------------- typing


def _bool_meaning(column: ColumnSpec) -> BoolMeaning:
    if column.name == "stockout":
        return "stockout"
    if column.name == "in_stock":
        return "in_stock"
    return "truth"


def _parse(column: ColumnSpec, values: pd.Series) -> ParsedColumn:
    if column.kind == "date":
        return parse_dates(values)
    if column.kind == "float":
        return parse_numbers(values)
    if column.kind == "bool":
        return parse_bools(values, _bool_meaning(column))
    return parse_strings(values)


_KIND_WORDS = {"date": "dates", "float": "numbers", "bool": "yes/no values", "string": "text"}
_KIND_WORD = {"date": "a date", "float": "a number", "bool": "a yes/no value", "string": "text"}


def type_table(spec: TableSpec, frame: pd.DataFrame, log: IssueLog) -> pd.DataFrame | None:
    """Parse every mapped column to its kind. Returns None if a required column is unreadable.

    A column whose values are mostly unreadable is usually a wrong mapping, so: a required
    column with no readable value at all is an error; an optional one is dropped (warning).
    Single unreadable values become missing and are handled by the cleaning rules.
    """
    typed: dict[str, pd.Series] = {}
    usable = True
    for column in spec.columns:
        if column.name not in frame.columns:
            continue
        raw = frame[column.name]
        parsed = _parse(column, raw)
        n_present = int((~is_blank(raw)).sum())
        n_read = int(parsed.values.notna().sum())
        what = _KIND_WORDS[column.kind]
        if n_present and n_read == 0:
            severity = "error" if column.required else "warning"
            fix = "Check the column mapping." if column.required else "The column is ignored."
            log.add(
                severity,
                "unparseable_values",
                spec.name,
                f"None of the values in {column.name!r} could be read as {what}. {fix}",
                count=parsed.n_failed,
                column=column.name,
                examples=parsed.failed_examples,
            )
            usable = usable and not column.required
            continue
        if parsed.n_failed:
            log.add(
                "warning",
                "unparseable_values",
                spec.name,
                f"{count(parsed.n_failed, 'value')} in {column.name!r} could not be read as "
                f"{_KIND_WORD[column.kind] if parsed.n_failed == 1 else what}; "
                f"{it_is(parsed.n_failed)} treated as missing.",
                count=parsed.n_failed,
                column=column.name,
                examples=parsed.failed_examples,
            )
        _note_date_order(spec.name, column, parsed, log)
        typed[column.name] = parsed.values
    if not usable:
        return None
    return pd.DataFrame(typed, index=frame.index)


def _note_date_order(
    table: TableName, column: ColumnSpec, parsed: ParsedColumn, log: IssueLog
) -> None:
    """Say how dates that read both ways (all days <= 12) were interpreted.

    Resolved by regularity (one reading gives a daily or weekly sequence, the other scatters)
    is reliable: info. Resolved by the day-first default is a guess: warning.
    """
    if not isinstance(parsed, ParsedDates) or not parsed.ambiguous:
        return
    if parsed.order == "dmy":
        reading = "day first (05.01 = 5 January)"
    else:
        reading = "month first (01.05 = 5 January)"
    severity: Severity
    if parsed.resolved_by == "regularity":
        reason = "because that reading gives a regular sequence of dates"
        severity = "info"
    else:
        reason = "by default; check the preview if your file is month first"
        severity = "warning"
    log.add(
        severity,
        "other",
        table,
        f"Every date in {column.name!r} could be read day-first or month-first; they were read "
        f"{reading} {reason}.",
        column=column.name,
    )


# --------------------------------------------------------------------------- shared rules


def _spec_columns(spec: TableSpec, frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[c for c in spec.column_names if c in frame.columns]].copy()


def drop_missing_required(spec: TableSpec, frame: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    """Drop rows without a value in a required column (one warning per column)."""
    keep = pd.Series(True, index=frame.index)
    for name in spec.required_columns:
        if name not in frame.columns:
            continue
        missing = frame[name].isna() & keep
        if missing.any():
            n = int(missing.sum())
            log.add(
                "warning",
                "missing_values",
                spec.name,
                f"{count_has(n, 'row')} no {name.replace('_', ' ')} (blank or unreadable); "
                f"{it_is(n)} dropped.",
                count=n,
                column=name,
                examples=row_examples(frame, missing, spec.key),
            )
        keep &= ~missing
    return frame[keep]


def drop_rows(
    frame: pd.DataFrame,
    mask: pd.Series,
    log: IssueLog,
    *,
    table: TableName,
    code: IssueCode,
    column: str,
    what: str,
    key: tuple[str, ...],
) -> pd.DataFrame:
    """Drop the rows in `mask` with a warning '<n> row(s) has/have <what>; ... dropped.'

    `what` follows "has"/"have": "a zero or negative price", for example.
    """
    mask = mask.fillna(False).astype(bool)
    if mask.any():
        n = int(mask.sum())
        log.add(
            "warning",
            code,
            table,
            f"{count_has(n, 'row')} {what}; {it_is(n)} dropped.",
            count=n,
            column=column,
            examples=row_examples(frame, mask, (*key, column)),
        )
    return frame[~mask]


def fix_original_price(
    frame: pd.DataFrame, log: IssueLog, table: TableName, key: tuple[str, ...]
) -> pd.DataFrame:
    """Fill missing list prices with the price and raise list prices below the price.

    Both fixes make the row "not discounted": that is the only safe reading, because the
    discount depth 1 - price/original is unknown (missing) or impossible (negative).
    """
    if "original_price" not in frame.columns:
        return frame
    original = frame["original_price"]
    missing = original.isna() | (original <= 0)
    if missing.all():
        frame["original_price"] = frame["price"]
        return frame
    if missing.any():
        n = int(missing.sum())
        log.add(
            "warning",
            "missing_values",
            table,
            f"{count_has(n, 'row')} no valid original price; it is set to the selling price "
            "(no discount).",
            count=n,
            column="original_price",
            examples=row_examples(frame, missing, key),
        )
        frame["original_price"] = original.where(~missing, frame["price"])
    limit = frame["original_price"] * (1 + PRICE_TOLERANCE)
    rounding = (frame["price"] > frame["original_price"]) & (frame["price"] <= limit)
    frame.loc[rounding, "original_price"] = frame.loc[rounding, "price"]
    above = frame["price"] > limit
    if above.any():
        n = int(above.sum())
        differ = (frame["price"] - frame["original_price"]).abs() > PRICE_TOLERANCE * frame["price"]
        # If most rows whose two prices differ have price > original, the columns are
        # probably mapped the wrong way round.
        hint = (
            " Most rows with two different prices are affected: are the price and "
            "original-price columns swapped?"
            if n >= 3 and n > 0.5 * int(differ.sum())
            else ""
        )
        log.add(
            "warning",
            "price_above_original",
            table,
            f"{count_has(n, 'row')} a price above the original price (a negative discount); "
            "the original price is raised to the price, so "
            f"{'it counts' if n == 1 else 'they count'} as not discounted.{hint}",
            count=n,
            column="original_price",
            examples=row_examples(frame, above, (*key, "price", "original_price")),
        )
        frame.loc[above, "original_price"] = frame.loc[above, "price"]
    return frame


def blank_non_positive(
    frame: pd.DataFrame, column: str, log: IssueLog, table: TableName, *, allow_zero: bool
) -> pd.DataFrame:
    """Turn impossible values of an optional number column into 'unknown' (NaN)."""
    if column not in frame.columns:
        return frame
    values = frame[column]
    bad = values < 0 if allow_zero else values <= 0
    if bad.any():
        n = int(bad.sum())
        sign = "negative" if allow_zero else "zero or negative"
        log.add(
            "warning",
            "negative_values",
            table,
            f"{count_has(n, 'row')} a {sign} {column.replace('_', ' ')}; it is treated as unknown.",
            count=n,
            column=column,
            examples=[format_value(v) for v in pd.unique(values[bad])[:5]],
        )
        frame[column] = values.where(~bad)
    return frame


# --------------------------------------------------------------------------- own sales


def _fix_stock_semantics(sales: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    """Detect closing stock mapped as opening stock, and convert it.

    Opening stock bounds the sales of the period: units_sold <= stock_on_hand. If that fails in
    more than 20% of rows, the column is almost certainly closing stock, and
    opening = closing + units_sold. Fewer violations are left alone (restocking during the
    period can explain them); those rows count as stockouts.
    """
    if "stock_on_hand" not in sales.columns:
        return sales
    stock = sales["stock_on_hand"]
    known = stock.notna()
    if not known.any():
        return sales
    impossible = known & (sales["units_sold"] > stock + 1e-9)
    share = float(impossible.sum() / known.sum())
    if share > END_OF_PERIOD_STOCK_SHARE:
        log.add(
            "warning",
            "other",
            "own_sales",
            f"In {percent(share)} of rows more units were sold than the stock at the start of "
            "the period, which is impossible for opening stock. The stock column looks like "
            "closing stock, so it is converted: opening stock = closing stock + units sold.",
            count=int(impossible.sum()),
            column="stock_on_hand",
            examples=row_examples(sales, impossible, (*_KEY_EXAMPLE, "units_sold")),
        )
        sales["stock_on_hand"] = stock + sales["units_sold"]
    elif impossible.any():
        n = int(impossible.sum())
        log.add(
            "info",
            "other",
            "own_sales",
            f"{count(n, 'row')} sold more units than the opening stock (restocked during the "
            f"period?); {'it counts as a stockout' if n == 1 else 'they count as stockouts'}.",
            count=n,
            column="stock_on_hand",
            examples=row_examples(sales, impossible, (*_KEY_EXAMPLE, "units_sold")),
        )
    return sales


def derive_stockout(sales: pd.DataFrame) -> pd.Series | None:
    """The stockout flag: the given flag where known, else units_sold >= opening stock.

    Returns None when the table has neither a flag nor a stock level. Unknown stock counts as
    "not sold out", the reading that leaves a row uncensored.
    """
    from_stock = None
    if "stock_on_hand" in sales.columns and sales["stock_on_hand"].notna().any():
        stock = sales["stock_on_hand"]
        from_stock = (stock.notna() & (sales["units_sold"] >= stock)).astype(bool)
    if "stockout" in sales.columns and sales["stockout"].notna().any():
        flag = sales["stockout"]
        fallback = from_stock if from_stock is not None else False
        return flag.where(flag.notna(), fallback).astype(bool)
    return from_stock


def _weighted(frame: pd.DataFrame, value: str, weights: pd.Series, groups: list[str]) -> pd.Series:
    """Per-group mean of `value` weighted by `weights`; the plain mean where weights sum to 0."""
    present = frame[value].notna()
    w = weights.where(present, 0.0)
    keys = [frame[g] for g in groups]
    total = (frame[value].fillna(0.0) * w).groupby(keys, sort=False).sum()
    weight = w.groupby(keys, sort=False).sum()
    plain = frame[value].groupby(keys, sort=False).mean()
    return (total / weight).where(weight > 0, plain)


def aggregate_sales(sales: pd.DataFrame) -> pd.DataFrame:
    """One row per (date, product): units and stock summed, prices weighted by units.

    Weighting price and original price by the same units keeps price <= original_price, and
    sum(price * units) stays equal to the revenue of the combined rows.
    """
    groups = ["date", "product_id"]
    grouped = sales.groupby(groups, sort=False)
    out = grouped["units_sold"].sum().to_frame()
    units = sales["units_sold"]
    for column in ("price", "original_price", "cost"):
        if column in sales.columns:
            out[column] = _weighted(sales, column, units, groups)
    if "stock_on_hand" in sales.columns:
        out["stock_on_hand"] = grouped["stock_on_hand"].sum(min_count=1)
    if "stockout" in sales.columns:
        out["stockout"] = grouped["stockout"].any()
    out = out.reset_index()
    return out[[c for c in sales.columns if c in out.columns]]


def _combine_sales_duplicates(sales: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    """Exact copies are dropped; other rows sharing (date, product) are combined.

    If most rows share their key with another row, the file is at a finer grain (one row per
    store or per sale): then identical rows can be genuine (two identical sales), so nothing is
    dropped and everything is summed.
    """
    key = ["date", "product_id"]
    shared_key = sales.duplicated(key, keep=False)
    if not shared_key.any():
        return sales
    fine_grain = float(shared_key.mean()) > FINE_GRAIN_SHARE
    if not fine_grain:
        exact = sales.duplicated(keep="first")
        if exact.any():
            n = int(exact.sum())
            log.add(
                "warning",
                "duplicate_rows",
                "own_sales",
                (
                    "1 row is an exact copy of another row; the copy is dropped (counting it "
                    "would double those sales)."
                    if n == 1
                    else f"{count(n, 'row')} are exact copies of other rows; the copies are "
                    "dropped (counting them would double those sales)."
                ),
                count=n,
                examples=row_examples(sales, exact, (*_KEY_EXAMPLE, "units_sold")),
            )
            sales = sales[~exact]
            shared_key = sales.duplicated(key, keep=False)
    if shared_key.any():
        n_rows = int(shared_key.sum())
        n_keys = int(sales.loc[shared_key, key].drop_duplicates().shape[0])
        how = (
            "units and stock are summed, prices averaged weighted by units, and the period is a "
            "stockout if any row sold out."
        )
        if fine_grain:
            message = (
                f"The file has several rows per product and period ({count(n_rows, 'row')} for "
                f"{count(n_keys, 'product-period')}), as with one row per store or per sale. "
                f"They are combined: {how}"
            )
        else:
            message = (
                f"{count_has(n_keys, 'product-period')} several different rows "
                f"({count(n_rows, 'row')} in all). They are combined: {how}"
            )
        log.add(
            "warning",
            "duplicate_rows",
            "own_sales",
            message,
            count=n_rows,
            examples=row_examples(sales, shared_key, _KEY_EXAMPLE),
        )
        sales = aggregate_sales(sales)
    return sales


def clean_own_sales(sales: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    """Apply every own-sales rule; the result has one valid row per (date, product)."""
    table: TableName = "own_sales"
    sales = _spec_columns(OWN_SALES, sales)
    sales = drop_missing_required(OWN_SALES, sales, log)
    sales = drop_rows(
        sales,
        sales["units_sold"] < 0,
        log,
        table=table,
        code="negative_values",
        column="units_sold",
        what="negative units sold (returns netted against sales?)",
        key=_KEY_EXAMPLE,
    )
    sales = drop_rows(
        sales,
        sales["price"] <= 0,
        log,
        table=table,
        code="non_positive_price",
        column="price",
        what="a zero or negative price (log price is undefined)",
        key=_KEY_EXAMPLE,
    )
    sales = fix_original_price(sales, log, table, _KEY_EXAMPLE)
    sales = blank_non_positive(sales, "stock_on_hand", log, table, allow_zero=True)
    sales = blank_non_positive(sales, "cost", log, table, allow_zero=False)
    sales = _fix_stock_semantics(sales, log)
    stockout = derive_stockout(sales)
    if stockout is not None:
        sales["stockout"] = stockout
    elif "stockout" in sales.columns:
        sales = sales.drop(columns="stockout")
    sales = _combine_sales_duplicates(sales, log)
    check_count_scale(sales, log)
    return sales.sort_values(["date", "product_id"], ignore_index=True)


def check_count_scale(sales: pd.DataFrame, log: IssueLog, *, min_periods: int = 10) -> None:
    """Warn when units sold vary less than counts can (variance below the mean).

    For counts Var(Y) >= E(Y) (Poisson: equal; negative binomial: larger), and for a rescaled
    quantity c*Y the ratio Var/E is multiplied by c. A median ratio well below 1 therefore means
    the units are not counts of items (weights, packs, thousands), and the count models
    (negative binomial) cannot fit them. The right factor is unknown, so nothing is changed.
    """
    units = sales.groupby("product_id")["units_sold"].agg(["mean", "var", "size"])
    units = units[(units["size"] >= min_periods) & (units["mean"] > 0)]
    if units.empty:
        return
    ratio = float((units["var"] / units["mean"]).median())
    if ratio < UNDERDISPERSION_RATIO:
        values = sales["units_sold"]
        whole = float(np.isclose(values, values.round()).mean())
        log.add(
            "warning",
            "other",
            "own_sales",
            f"Units sold vary less than counts of items can (median variance/mean per product "
            f"{ratio:.2f}, below 1; {percent(whole)} of values are whole numbers). Are they in a "
            "larger "
            "unit (kg, packs, thousands)? The count models need item counts and may not "
            "converge: multiply the column to its natural unit. Nothing is changed.",
            column="units_sold",
            count=len(units),
        )


# --------------------------------------------------------------------------- competitors


def clean_competitors(
    competitors: pd.DataFrame, log: IssueLog, sales_products: set[str] | None
) -> pd.DataFrame:
    """Competitor prices: valid rows, filled defaults, one row per (date, competitor, product).

    Several observations of one competitor on one day (price checks several times a day) are
    averaged; the product counts as in stock if it was in stock at any check. Rows for
    products we do not sell are dropped: they cannot enter any model of our sales.
    """
    table: TableName = "competitor_prices"
    key = COMPETITOR_PRICES.key
    comp = _spec_columns(COMPETITOR_PRICES, competitors)
    comp = drop_missing_required(COMPETITOR_PRICES, comp, log)
    comp = drop_rows(
        comp,
        comp["price"] <= 0,
        log,
        table=table,
        code="non_positive_price",
        column="price",
        what="a zero or negative competitor price",
        key=key,
    )
    if "original_price" not in comp.columns:
        comp["original_price"] = comp["price"]
    comp = fix_original_price(comp, log, table, key)
    if "in_stock" in comp.columns and comp["in_stock"].isna().any():
        n = int(comp["in_stock"].isna().sum())
        if n < len(comp):
            log.add(
                "info",
                "missing_values",
                table,
                f"{count_has(n, 'row')} no in-stock value; the product is assumed in stock.",
                count=n,
                column="in_stock",
            )
    in_stock = comp["in_stock"] if "in_stock" in comp.columns else pd.Series(True, comp.index)
    comp["in_stock"] = in_stock.where(in_stock.notna(), True).astype(bool)

    repeated = comp.duplicated(list(key), keep=False)
    if repeated.any():
        n_rows = int(repeated.sum())
        log.add(
            "warning",
            "duplicate_rows",
            table,
            f"{count(n_rows, 'row')} repeat a (date, competitor, product), for example several "
            "price checks a day; they are averaged, and the product counts as in stock if it "
            "was in stock at any check.",
            count=n_rows,
            examples=row_examples(comp, repeated, key),
        )
        grouped = comp.groupby(list(key), sort=False)
        comp = grouped.agg(
            price=("price", "mean"),
            original_price=("original_price", "mean"),
            in_stock=("in_stock", "any"),
        ).reset_index()

    if sales_products is not None:
        unknown = ~comp["product_id"].isin(sales_products)
        if unknown.any():
            n = int(unknown.sum())
            products = pd.unique(comp.loc[unknown, "product_id"])
            log.add(
                "warning",
                "unknown_products",
                table,
                f"{count_is(n, 'row')} for {count(len(products), 'product')} that "
                f"{verb(len(products), 'is')} not in the sales table; {it_is(n)} dropped.",
                count=n,
                column="product_id",
                examples=products[:5],
            )
            comp = comp[~unknown]
    columns = [c for c in COMPETITOR_PRICES.column_names if c in comp.columns]
    return comp[columns].sort_values(list(key), ignore_index=True)


# --------------------------------------------------------------------------- products


def clean_products(
    products: pd.DataFrame, log: IssueLog, sales_products: list[str]
) -> pd.DataFrame:
    """One row per product we sell, with a category and a name.

    Missing categories become 'Uncategorised' (so they do not silently join another category's
    elasticity); products sold but absent from the table are added the same way.
    """
    table: TableName = "products"
    prods = _spec_columns(PRODUCTS, products)
    prods = drop_missing_required(PRODUCTS, prods, log)
    repeated = prods.duplicated("product_id", keep="first")
    if repeated.any():
        n = int(repeated.sum())
        log.add(
            "warning",
            "duplicate_rows",
            table,
            f"{count(n, 'product')} {verb(n, 'appears')} more than once; the first row of "
            f"{'it' if n == 1 else 'each'} is kept.",
            count=n,
            column="product_id",
            examples=pd.unique(prods.loc[repeated, "product_id"])[:5],
        )
        prods = prods[~repeated]
    prods = blank_non_positive(prods, "unit_cost", log, table, allow_zero=False)

    if "category" in prods.columns:
        missing = prods["category"].isna()
        if missing.any():
            n = int(missing.sum())
            log.add(
                "warning",
                "missing_values",
                table,
                f"{count_has(n, 'product')} no category; {it_is(n)} put in '{UNCATEGORISED}'.",
                count=n,
                column="category",
                examples=prods.loc[missing, "product_id"].head(5),
            )
            prods["category"] = prods["category"].fillna(UNCATEGORISED)
    else:
        prods["category"] = DEFAULT_CATEGORY

    sold = set(sales_products)
    unknown = ~prods["product_id"].isin(sold)
    if unknown.any():
        n = int(unknown.sum())
        log.add(
            "info",
            "unknown_products",
            table,
            f"{count(n, 'product')} in the products table {verb(n, 'has')} no sales; "
            f"{it_is(n)} ignored.",
            count=n,
            column="product_id",
            examples=prods.loc[unknown, "product_id"].head(5),
        )
        prods = prods[~unknown]
    absent = sorted(sold - set(prods["product_id"].unique()))
    if absent:
        log.add(
            "warning",
            "missing_values",
            table,
            f"{count(len(absent), 'product')} with sales {verb(len(absent), 'is')} missing from "
            f"the products table; {it_is(len(absent))} put in '{UNCATEGORISED}'.",
            count=len(absent),
            column="product_id",
            examples=absent[:5],
        )
        extra = pd.DataFrame({"product_id": pd.Series(absent, dtype="str")})
        extra["category"] = UNCATEGORISED
        prods = pd.concat([prods, extra], ignore_index=True)
    return finish_products(prods)


def default_products(sales_products: list[str]) -> pd.DataFrame:
    """The products table used when none was uploaded: one category 'all'."""
    ids = pd.Series(sorted(sales_products), dtype="str")
    return finish_products(pd.DataFrame({"product_id": ids, "category": DEFAULT_CATEGORY}))


def finish_products(prods: pd.DataFrame) -> pd.DataFrame:
    """Fill names, fix dtypes and order columns as in the spec."""
    prods = prods.copy()
    name = prods["name"] if "name" in prods.columns else pd.Series(np.nan, index=prods.index)
    prods["name"] = name.where(name.notna(), prods["product_id"])
    for column in ("product_id", "category", "brand", "name"):
        if column in prods.columns:
            prods[column] = prods[column].astype("str")
    if "unit_cost" in prods.columns:
        prods["unit_cost"] = prods["unit_cost"].astype(float)
    columns = [c for c in PRODUCTS.column_names if c in prods.columns]
    return prods[columns].reset_index(drop=True)


# --------------------------------------------------------------------------- calendar

_HOLIDAY_WORDS = ("holiday", "public", "bank", "national", "religious")


def _calendar_kind(event: pd.Series, kind: pd.Series | None) -> pd.Series:
    """'holiday' or 'retail': from the uploaded kind if it says so, else from the known events."""
    known = event.map(lambda key: EVENTS[key].kind if key in EVENTS else "retail")
    if kind is None:
        return known.astype("str")
    text = kind.astype("str").str.lower()
    said_holiday = text.str.contains("|".join(_HOLIDAY_WORDS), regex=True, na=False)
    said_retail = kind.notna() & ~said_holiday
    result = known.where(~said_holiday, "holiday").where(~said_retail, "retail")
    return result.astype("str")


def clean_calendar(calendar: pd.DataFrame, log: IssueLog) -> pd.DataFrame:
    """Event days with machine keys ('New Year' -> 'new_year') and a holiday/retail kind."""
    table: TableName = "calendar"
    cal = _spec_columns(CALENDAR, calendar)
    cal = drop_missing_required(CALENDAR, cal, log)
    events = cal["event"].map(normalise_name)
    blank = events == ""
    cal = cal[~blank]
    events = events[~blank]
    kind = cal["kind"] if "kind" in cal.columns else None
    cal = pd.DataFrame(
        {
            "date": cal["date"],
            "event": events.astype("str"),
            "kind": _calendar_kind(events, kind),
        }
    )
    repeated = cal.duplicated(["date", "event"], keep="first")
    if repeated.any():
        n = int(repeated.sum())
        log.add(
            "info",
            "duplicate_rows",
            table,
            f"{count(n, 'row')} {verb(n, 'repeats')} a (date, event); "
            f"{'the copy is' if n == 1 else 'the copies are'} dropped.",
            count=n,
            examples=row_examples(cal, repeated, ("date", "event")),
        )
        cal = cal[~repeated]
    return cal.sort_values(["date", "event"], ignore_index=True)
