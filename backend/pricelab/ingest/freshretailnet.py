"""FreshRetailNet-50K: download, sample selection and the adapter to our schema (PLAN 5.3).

Source: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K (Dingdong-Inc,
licence CC BY 4.0, which allows redistribution with attribution). 50,000 store-product series
of 90 days (2024-03-28 to 2024-06-25) of an online fresh-grocery retailer in China.

Column semantics, from the dataset card and checked on the data itself:

- `discount` is a **price ratio**, not a discount rate: "1.0 means no discount, 0.9 means 10%
  off". There are no absolute prices. About 0.4% of rows have discount = 0, concentrated in a
  few hundred series with *high* sales, so 0 is a missing value, not a free product.
- `sale_amount` is the daily quantity "after global normalization (multiplied by a specific
  coefficient)": not whole units. `hours_sale` (24 values) sums to it exactly.
- `hours_stock_status` holds 24 hourly flags with **1 = out of stock**; `stock_hour6_22_cnt`
  is the number of out-of-stock hours from 6:00 to 22:00, i.e. the sum of hours 6..21 of
  `hours_stock_status` (this identity holds on every row checked). Sales in out-of-stock hours
  are about 10 times lower than in in-stock hours.
- `holiday_flag` is one value per date for all series. It marks **every weekend** and the
  public holidays (Qingming 4-6 April, Labour Day 1-5 May, Dragon Boat 8-10 June 2024).
- `activity_flag` marks a promotion; 98% of promotion days are discounted.

Adapter (one series = one (store, product) pair = one of our products):

    product_id     = "S<store>-P<product>"
    units_sold     = UNITS_SCALE (10) x sale_amount (see `UNITS_SCALE` for why)
    original_price = 1.0 (normalised list price), raised to the ratio in the rare rows where
                     the ratio is above 1
    price          = discount (the ratio): log(price) = log(discount), so the elasticity is
                     identified from discount variation only
    stockout       = at least one out-of-stock hour between 6:00 and 22:00; the day's sales are
                     then a lower bound on its demand (censored)
    category       = first_category_id ("Category 4")
    calendar       = runs of holiday_flag days that contain a weekday (the public holidays);
                     plain weekends are left to the day-of-week effects, since putting them in
                     the calendar would duplicate (be collinear with) the weekend dummies.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pricelab.errors import PriceLabError
from pricelab.progress import ProgressFn, noop_progress
from pricelab.text import count, listing, number, percent, verb

SOURCE_URL = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"
REVISION = "c374e85975c82816c495acfa904cc55ab14a47d3"
"""The dataset commit the sample was built from (pinned so the download never changes)."""
TRAIN_URL = f"{SOURCE_URL}/resolve/{REVISION}/data/train.parquet"
TRAIN_SHA256 = "6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d"
TRAIN_BYTES = 106_436_287
MAX_DOWNLOAD_BYTES = 500 * 1024**2
LICENCE = "CC BY 4.0 (Creative Commons Attribution 4.0 International); data developer Dingdong-Inc"
CITATION = (
    "Wang Y., Gu J., Long L., Li X., Shen L., Fu Z., Zhou X., Jiang X. (2025). FreshRetailNet-50K: "
    "A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in "
    "Fresh Retail. arXiv:2505.16319."
)

SAMPLE_CATEGORIES = 6
SAMPLE_PER_CATEGORY = 50
SAMPLE_SEED = 20250508
"""Seed of the sample selection (the dataset's release date, 8 May 2025)."""

UNITS_SCALE = 10.0
"""`units_sold = 10 * sale_amount`.

`sale_amount` is unit sales multiplied by an undisclosed constant c and is recorded in steps of
0.1 (98% of values are whole multiples of 0.1). In that scale the data are *under*-dispersed:
the per-series variance/mean ratio has a median of about 0.2, while counts satisfy
Var >= mean, so a negative-binomial model (Var = mu + mu^2/theta) cannot fit and its fit does
not converge. Since Var(cY) / E(cY) = c * Var(Y) / E(Y), multiplying by 10 restores whole
numbers for 98% of rows and a variance/mean ratio of about 2, typical of retail counts. With a
log link the constant only shifts the intercepts (log E[10Y] = log 10 + log E[Y]), so
elasticities and percentage lifts are unchanged; only sales levels depend on it."""

STOCK_HOURS = slice(6, 22)
"""Hours 6:00-21:59: the hours that `stock_hour6_22_cnt` counts."""

SCALAR_COLUMNS = (
    "store_id",
    "product_id",
    "first_category_id",
    "dt",
    "sale_amount",
    "discount",
    "stock_hour6_22_cnt",
    "holiday_flag",
    "activity_flag",
)

CHINA_HOLIDAYS_2024: tuple[tuple[str, date, date], ...] = (
    ("new_year", date(2024, 1, 1), date(2024, 1, 1)),
    ("spring_festival", date(2024, 2, 10), date(2024, 2, 17)),
    ("qingming_festival", date(2024, 4, 4), date(2024, 4, 6)),
    ("labour_day", date(2024, 5, 1), date(2024, 5, 5)),
    ("dragon_boat_festival", date(2024, 6, 8), date(2024, 6, 10)),
    ("mid_autumn_festival", date(2024, 9, 15), date(2024, 9, 17)),
    ("national_day", date(2024, 10, 1), date(2024, 10, 7)),
)
"""Mainland China public holidays of 2024 (State Council schedule). Used only to *name* the
holiday periods that `holiday_flag` marks; the flag itself decides which days are holidays."""


class DownloadFailed(PriceLabError):
    status, code = 502, "internal"


# --------------------------------------------------------------------------- download


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_train_path(raw_dir: Path) -> Path:
    return raw_dir / "freshretailnet" / "train.parquet"


def download_train(raw_dir: Path, progress: ProgressFn = noop_progress) -> Path:
    """Download the 106 MB training file (once) and verify its SHA-256 against the Hub's.

    The size is checked before anything is written; the file is written to `*.part` and only
    renamed when the checksum matches, so a broken download never looks complete.
    """
    target = raw_train_path(raw_dir)
    if target.is_file() and target.stat().st_size == TRAIN_BYTES:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    digest = hashlib.sha256()
    try:
        with httpx.stream("GET", TRAIN_URL, follow_redirects=True, timeout=60.0) as response:
            response.raise_for_status()
            size = int(response.headers.get("content-length") or TRAIN_BYTES)
            if size > MAX_DOWNLOAD_BYTES:
                raise DownloadFailed(
                    f"The download would be {number(size / 1024**2, 0)} MB, more than the "
                    f"{number(MAX_DOWNLOAD_BYTES / 1024**2, 0)} MB allowed; refused."
                )
            done = 0
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes(1 << 20):
                    handle.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    progress(
                        min(done / size, 1.0),
                        f"Downloading: {number(done / 1024**2, 0)} of "
                        f"{number(size / 1024**2, 0)} MB",
                    )
    except httpx.HTTPError as exc:
        partial.unlink(missing_ok=True)
        raise DownloadFailed(f"Downloading FreshRetailNet-50K failed: {exc}") from exc
    if digest.hexdigest() != TRAIN_SHA256:
        partial.unlink(missing_ok=True)
        raise DownloadFailed("The downloaded file does not match the expected checksum.")
    partial.replace(target)
    return target


# --------------------------------------------------------------------------- sample selection


def eligible_series(scalars: pd.DataFrame) -> pd.DataFrame:
    """Series usable for price-response modelling, one row per (store, product).

    Eligible: every date of the file present, a valid price ratio (0 < discount <= 1) on every
    day, and at least two different ratios (a constant price carries no information about the
    response to price).
    """
    n_dates = scalars["dt"].nunique()
    valid = (scalars["discount"] > 0) & (scalars["discount"] <= 1)
    per = (
        scalars.assign(valid=valid)
        .groupby(["store_id", "product_id"], sort=True)
        .agg(
            category=("first_category_id", "first"),
            n_days=("dt", "nunique"),
            all_valid=("valid", "all"),
            n_prices=("discount", "nunique"),
        )
        .reset_index()
    )
    keep = (per["n_days"] == n_dates) & per["all_valid"] & (per["n_prices"] >= 2)
    return per.loc[keep, ["store_id", "product_id", "category"]].reset_index(drop=True)


def choose_series(
    eligible: pd.DataFrame, *, n_categories: int, per_category: int, seed: int
) -> pd.DataFrame:
    """`per_category` random series from each of the `n_categories` largest categories.

    Few categories with many series each (rather than all 32 categories with a handful each)
    give every per-category elasticity enough data to be estimated.
    """
    sizes = eligible["category"].value_counts()
    sizes = sizes[sizes >= per_category]
    top = sizes.sort_values(ascending=False, kind="stable").index[:n_categories]
    rng = np.random.default_rng(seed)
    chosen = []
    for category in sorted(top):
        pool = eligible[eligible["category"] == category].sort_values(["store_id", "product_id"])
        picks = rng.choice(len(pool), size=per_category, replace=False)
        chosen.append(pool.iloc[np.sort(picks)])
    return pd.concat(chosen, ignore_index=True)


def _series_key(store: pa.Array | np.ndarray, product: pa.Array | np.ndarray) -> np.ndarray:
    return np.asarray(store, dtype=np.int64) * 100_000 + np.asarray(product, dtype=np.int64)


def build_sample(train_path: Path, output: Path, progress: ProgressFn = noop_progress) -> Path:
    """Write the sample (all original columns of the chosen series) to `output` (parquet).

    The large file is streamed in batches and filtered in Arrow, so memory stays small even
    though the hourly list columns of all 4.5 million rows would need gigabytes in pandas.
    """
    progress(0.0, "Choosing the sample series")
    scalars = pd.read_parquet(train_path, columns=list(SCALAR_COLUMNS))
    chosen = choose_series(
        eligible_series(scalars),
        n_categories=SAMPLE_CATEGORIES,
        per_category=SAMPLE_PER_CATEGORY,
        seed=SAMPLE_SEED,
    )
    wanted = pa.array(_series_key(chosen["store_id"], chosen["product_id"]))
    parquet = pq.ParquetFile(train_path)
    parts: list[pa.Table] = []
    total = parquet.metadata.num_rows
    seen = 0
    for batch in parquet.iter_batches(batch_size=200_000):
        keys = pa.array(_series_key(batch.column("store_id"), batch.column("product_id")))
        parts.append(pa.Table.from_batches([batch]).filter(pc.is_in(keys, value_set=wanted)))
        seen += batch.num_rows
        progress(0.1 + 0.8 * seen / total, "Extracting the sample series")
    table = pa.concat_tables(parts).sort_by(
        [("store_id", "ascending"), ("product_id", "ascending"), ("dt", "ascending")]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output, compression="zstd", compression_level=9)
    progress(1.0, "Sample written")
    return output


# --------------------------------------------------------------------------- adapter


@dataclass(frozen=True)
class AdaptedTables:
    own_sales: pd.DataFrame
    products: pd.DataFrame
    calendar: pd.DataFrame
    notes: list[str]


def series_ids(store: pd.Series, product: pd.Series) -> pd.Series:
    """Our product id for a (store, product) series, e.g. 'S012-P345'."""
    return ("S" + store.astype(int).astype(str).str.zfill(3)) + (
        "-P" + product.astype(int).astype(str).str.zfill(3)
    )


def out_of_stock_hours(raw: pd.DataFrame) -> pd.Series:
    """Out-of-stock hours between 6:00 and 22:00 (from the hourly flags if the count is absent)."""
    if "stock_hour6_22_cnt" in raw.columns:
        return raw["stock_hour6_22_cnt"].astype(float)
    hourly = np.stack(raw["hours_stock_status"].to_numpy())
    return pd.Series(hourly[:, STOCK_HOURS].sum(axis=1).astype(float), index=raw.index)


def _holiday_name(first: date, last: date) -> str:
    for key, start, end in CHINA_HOLIDAYS_2024:
        if first <= end and start <= last:
            return key
    return "public_holiday"


def holiday_calendar(raw: pd.DataFrame) -> pd.DataFrame:
    """Calendar rows for the public holidays marked by `holiday_flag`.

    The flag is one value per date; a run of consecutive flagged dates is a holiday only if it
    contains a weekday (Monday to Friday). A run that is just a Saturday and Sunday is an
    ordinary weekend.
    """
    flags = raw.groupby("dt")["holiday_flag"].max().sort_index()
    days = pd.DatetimeIndex(pd.to_datetime(flags.index))
    flagged = flags.to_numpy() > 0
    run_id = np.cumsum(np.r_[True, flagged[1:] != flagged[:-1]])
    rows: list[tuple[pd.Timestamp, str]] = []
    for run in np.unique(run_id[flagged]):
        run_days = days[run_id == run]
        if (run_days.day_of_week < 5).any():
            name = _holiday_name(run_days[0].date(), run_days[-1].date())
            rows.extend((day, name) for day in run_days)
    calendar = pd.DataFrame(rows, columns=["date", "event"])
    calendar["date"] = pd.to_datetime(calendar["date"]).astype("datetime64[ns]")
    calendar["event"] = calendar["event"].astype("str")
    calendar["kind"] = pd.Series("holiday", index=calendar.index, dtype="str")
    return calendar


def adapt(raw: pd.DataFrame, *, source_note: str | None = None) -> AdaptedTables:
    """Map FreshRetailNet rows (original column names) to our tables. See the module docstring."""
    ids = series_ids(raw["store_id"], raw["product_id"])
    ratio = raw["discount"].astype(float)
    valid = ratio > 0
    sales = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["dt"]).dt.normalize().astype("datetime64[ns]"),
            "product_id": ids.astype("str"),
            "units_sold": raw["sale_amount"].astype(float) * UNITS_SCALE,
            "price": ratio,
            "original_price": np.maximum(ratio, 1.0),
            "stockout": out_of_stock_hours(raw) > 0,
        }
    )[valid.to_numpy()]
    sales = sales.sort_values(["date", "product_id"], ignore_index=True)

    first = raw.drop_duplicates(["store_id", "product_id"])
    products = pd.DataFrame(
        {
            "product_id": series_ids(first["store_id"], first["product_id"]).astype("str"),
            "category": ("Category " + first["first_category_id"].astype(int).astype(str)).astype(
                "str"
            ),
            "name": (
                "Product "
                + first["product_id"].astype(int).astype(str)
                + " at store "
                + first["store_id"].astype(int).astype(str)
            ).astype("str"),
        }
    )
    products = products[products["product_id"].isin(sales["product_id"].unique())]
    products = products.sort_values("product_id", ignore_index=True)
    calendar = holiday_calendar(raw)
    notes = _notes(raw, sales, calendar, n_dropped=int((~valid).sum()), source_note=source_note)
    return AdaptedTables(sales, products, calendar, notes)


def _notes(
    raw: pd.DataFrame,
    sales: pd.DataFrame,
    calendar: pd.DataFrame,
    *,
    n_dropped: int,
    source_note: str | None,
) -> list[str]:
    discounted = float((sales["price"] < sales["original_price"]).mean()) if len(sales) else 0.0
    stockout = float(sales["stockout"].mean()) if len(sales) else 0.0
    units = sales["units_sold"]
    whole = float(np.isclose(units, units.round()).mean()) if len(sales) else 0.0
    notes = [
        "Real data, not Georgian electronics: daily sales of perishable fresh-grocery products "
        "at an online retailer in China (FreshRetailNet-50K by Dingdong-Inc, CC BY 4.0). It "
        "shows the method working on real data; its numbers say nothing about electronics "
        "prices in Georgia. Category and product names are encoded ids in the source.",
    ]
    if source_note:
        notes.append(source_note)
    notes += [
        "There are no absolute prices: the source gives only the ratio of price to list price "
        "(0.9 = 10% off). Every product's original price is set to 1.0 and its price to that "
        "ratio, so prices are shown as shares of the list price (0.80 of the list price = 20% "
        f"off) and revenue is in list-price units. {percent(discounted)} of product-days are "
        "discounted.",
        "Sales are normalised quantities: the publisher multiplied unit sales by an undisclosed "
        "constant and recorded them in steps of 0.1. In that scale they vary less than counts "
        "can (variance below the mean), which a count model cannot fit, so they are multiplied "
        f"by {UNITS_SCALE:g} ({percent(whole)} become whole numbers; median variance/mean "
        f"{_dispersion_ratio(sales):.1f}). Elasticities and percentage lifts do not depend on "
        "this constant; sales levels and revenue do.",
        f"A day counts as a stockout when the product was out of stock for at least one hour "
        f"between 6:00 and 22:00 ({percent(stockout)} of product-days). Its sales are then a "
        "lower bound on demand. Stock levels are unknown, so what-if answers are not capped by "
        "stock.",
        _holiday_note(calendar),
        _promotion_note(raw),
        "Weather columns (precipitation, temperature, humidity, wind) are not used.",
        f"The history is {count(sales['date'].nunique(), 'day')} long: the accuracy test needs "
        "a test window of at most 4 weeks (with 8 weeks there would be too little training "
        "data).",
    ]
    if n_dropped:
        notes.append(
            f"{count(n_dropped, 'row')} with a price ratio of 0 (a missing value in the source) "
            f"{verb(n_dropped, 'was')} dropped."
        )
    return notes


def _dispersion_ratio(sales: pd.DataFrame) -> float:
    """Median over products of variance / mean of units sold (about 1 for Poisson counts)."""
    grouped = sales.groupby("product_id")["units_sold"]
    ratio = (grouped.var() / grouped.mean()).replace([np.inf, -np.inf], np.nan).dropna()
    return float(ratio.median()) if len(ratio) else float("nan")


def _holiday_note(calendar: pd.DataFrame) -> str:
    names = list(dict.fromkeys(calendar["event"]))
    listed = listing(n.replace("_", " ") for n in names) if names else "none in range"
    return (
        "Holidays come from the source's holiday_flag. It marks every weekend as well as public "
        "holidays, so only runs of days off that include a weekday become calendar events "
        f"({listed}); ordinary weekends are left to the day-of-week effects. The built-in "
        "Georgian calendar is not used for this data."
    )


def _promotion_note(raw: pd.DataFrame) -> str:
    if "activity_flag" not in raw.columns:
        return "The source's promotion flag (activity_flag) is not in this file."
    promo = raw["activity_flag"] > 0
    with_discount = float((raw.loc[promo, "discount"] < 1).mean()) if promo.any() else 0.0
    return (
        "The promotion flag (activity_flag) has no column in our schema and is not used. "
        f"{percent(with_discount)} of promotion days are also discounted, so the estimated price "
        "effect includes the promotion's own lift (banners, placement) and probably overstates "
        "pure price sensitivity."
    )
