"""The design matrix of the forward models, built from a scenario table (`models.demand`).

A `FeatureSpec` is learned once from the training history (reference prices, thresholds, which
terms the data can support) and then reused for every prediction, so a model predicts any
scenario (another price, another day, a future date) with exactly the features it was fitted on.

Columns (term keys, in this order; product fixed effects are handled by the models):

    elasticity:<c>            log(p / p̄_i) · 1[category = c]
    cross:<c>                 log(q / p̄_i) · 1[category = c]
    competitor_price_missing  1 when the row has no competitor price (only if some rows lack one)
    rho                       share of competitors out of stock
    own_low_stock             1 when 0 < stock_on_hand <= max(1, 2 · typical daily sales)
    event:<e>                 event exposure with build-up (`features.calendar`)
    dow:<Tue..Sun>            day of week (Monday is the reference), daily data only
    season:<c>:<sin1..cos2>   yearly Fourier terms per category, histories of a year or more

p̄_i, the product's *typical price*, is the median `original_price` over the training history: a
robust "list price" that ignores discounts and is defined for real data too (where it falls back
to the median selling price if no list price was given). Because every model has product fixed
effects, the choice of p̄_i only moves the product's intercept, never the elasticity:
ε · log(p / p̄) = ε · log p - ε · log p̄, and the last term is a per-product constant.

Missing inputs degrade gracefully: no competitor data drops `cross:*`, `rho` and the missing
flag; no stock drops `own_low_stock`; weekly data has no day of week; a history shorter than a
year has no yearly seasonality. Terms without variation in the data, or exactly collinear with
earlier terms once product effects are accounted for, are dropped. Each drop gives a `Notice`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pricelab.errors import InvalidInput
from pricelab.features.calendar import (
    WEEKDAY_NAMES,
    EventCalendar,
    day_numbers,
    event_exposure,
    extended_calendar,
    fourier_names,
    fourier_terms,
    listed_matrix,
    weekday,
    weekly_event_exposure,
)
from pricelab.retail_calendar import event_label
from pricelab.schema import Frequency, Notice
from pricelab.text import count, listing, plural, verb

DEFAULT_CATEGORY = "all"
FOURIER_ORDER = 2
MIN_SEASON_DAYS = 365
"""Yearly seasonality needs at least a full year of history."""
MIN_EVENT_ROWS = 10
"""An event needs this many rows with non-zero exposure in the training data to be estimated."""
LOW_STOCK_COVER_DAYS = 2.0
COLLINEARITY_TOL = 1e-6
"""A unit-norm column whose part not explained by earlier columns is shorter than this is
treated as collinear."""


@dataclass(frozen=True)
class FeatureSpec:
    """Everything needed to turn a scenario table into design-matrix columns, learned from the
    training history. Arrays are aligned with `product_ids`."""

    product_ids: tuple[str, ...]
    categories: tuple[str, ...]
    category_index: np.ndarray
    """Index into `categories`, per product."""
    ref_price: np.ndarray
    """p̄_i: median list price over the training history."""
    low_stock_threshold: np.ndarray
    competitor_gap_fill: np.ndarray
    """Typical log(q / p̄_i), used for rows without a competitor price."""
    oos_share_fill: np.ndarray
    calendar: EventCalendar
    events: tuple[str, ...]
    frequency: Frequency
    use_competitors: bool
    use_competitor_missing: bool
    use_stock: bool
    use_dow: bool
    use_season: bool
    fourier_order: int = FOURIER_ORDER
    terms: tuple[str, ...] = ()
    """The columns `build_design` returns, after dropping unsupported terms."""

    def category_of(self, product_id: str) -> str:
        codes = product_codes(self, [product_id])
        return self.categories[int(self.category_index[codes[0]])]


@dataclass(frozen=True)
class Design:
    X: np.ndarray
    """(rows, terms) design matrix, without product fixed effects."""
    names: list[str]
    product_codes: np.ndarray
    """Index of each row's product in `FeatureSpec.product_ids` (the fixed-effect index)."""


# --------------------------------------------------------------------------- learning a spec


def learn_feature_spec(
    history: pd.DataFrame,
    products: pd.DataFrame,
    calendar: pd.DataFrame,
    frequency: Frequency = "daily",
) -> tuple[FeatureSpec, list[Notice]]:
    """Learn the feature definitions from a history scenario table (with `units_sold` and
    `stockout`), the product table and the calendar. Returns the spec and plain-English notices
    about every dropped or degraded term."""
    if history.empty:
        raise InvalidInput("There is no sales history to fit a model on.")
    notices: list[Notice] = []
    ids = tuple(sorted(history["product_id"].astype("str").unique().tolist()))
    categories, category_index = _categories(ids, products)
    grouped = history.groupby(history["product_id"].astype("str"), sort=True)
    ref_price = grouped["original_price"].median().reindex(ids).to_numpy(dtype=float)
    typical = (
        history.loc[~history["stockout"].astype(bool)]
        .groupby("product_id")["units_sold"]
        .mean()
        .reindex(ids)
        .fillna(grouped["units_sold"].mean().reindex(ids))
        .to_numpy(dtype=float)
    )
    low_stock_threshold = np.maximum(1.0, LOW_STOCK_COVER_DAYS * np.nan_to_num(typical))

    has_competitors = bool(history["competitor_price"].notna().any())
    codes = pd.Index(ids).get_indexer(history["product_id"].astype("str"))
    gap = np.log(history["competitor_price"].to_numpy(dtype=float) / ref_price[codes])
    gap_fill = (
        pd.Series(gap).groupby(codes).median().reindex(range(len(ids))).fillna(0.0).to_numpy()
    )
    oos_fill = (
        history["competitor_out_of_stock_share"]
        .groupby(codes)
        .mean()
        .reindex(range(len(ids)))
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    if not has_competitors:
        notices.append(
            Notice(
                level="info",
                code="no_competitor_data",
                message="No competitor prices: the competitor-price and competitor-stockout "
                "terms are left out of the models.",
            )
        )
    has_stock = bool(history["stock_on_hand"].notna().any() or history["stockout"].any())
    if not has_stock:
        notices.append(
            Notice(
                level="warning",
                code="no_stock_data",
                message="No stock information: sold-out days cannot be recognised, so the "
                "stockout correction (M2) and the low-stock term are skipped.",
            )
        )
    use_dow = frequency == "daily"
    if not use_dow:
        notices.append(
            Notice(
                level="info",
                code="no_day_of_week",
                message=f"The data is {frequency}, so there is no day-of-week effect.",
            )
        )
    first, last = history["date"].min(), history["date"].max()
    span_days = int((last - first).days) + 1
    use_season = span_days >= MIN_SEASON_DAYS
    if not use_season:
        notices.append(
            Notice(
                level="info",
                code="short_history",
                message=f"The history covers {count(span_days, 'day')}, less than a year, so "
                "yearly seasonality is not modelled (events still are).",
            )
        )

    event_calendar = extended_calendar(calendar, pd.Timestamp(last).date())
    spec = FeatureSpec(
        product_ids=ids,
        categories=categories,
        category_index=category_index,
        ref_price=ref_price,
        low_stock_threshold=low_stock_threshold,
        competitor_gap_fill=gap_fill,
        oos_share_fill=oos_fill,
        calendar=event_calendar,
        events=event_calendar.keys,
        frequency=frequency,
        use_competitors=has_competitors,
        use_competitor_missing=has_competitors and bool(history["competitor_price"].isna().any()),
        use_stock=bool(history["stock_on_hand"].notna().any()),
        use_dow=use_dow,
        use_season=use_season,
    )
    candidates = _all_columns(history, spec)
    units = history["units_sold"].to_numpy(dtype=float)
    kept, rare_events, separated, collinear = _supported_terms(candidates, codes, len(ids), units)
    if rare_events:
        n = len(rare_events)
        labels = listing(event_label(e.removeprefix("event:")) for e in rare_events)
        notices.append(
            Notice(
                level="info",
                code="events_dropped",
                message=f"Too few days in the data to estimate {plural('this', n)} "
                f"{plural('event', n)}: {labels}.",
            )
        )
    if separated:
        n = len(separated)
        notices.append(
            Notice(
                level="info",
                code="terms_without_sales",
                message=f"Left out because nothing sold on any day {'it' if n == 1 else 'they'} "
                f"{verb(n, 'applies')} to, so {'its effect' if n == 1 else 'their effects'} "
                f"cannot be estimated (the estimate would run off to minus infinity): "
                f"{listing(term_name(t) for t in separated)}.",
            )
        )
    if collinear:
        n = len(collinear)
        notices.append(
            Notice(
                level="info",
                code="terms_dropped",
                message=f"Left out because the data cannot separate {'it' if n == 1 else 'them'} "
                "from other terms (no variation, or perfectly collinear): "
                f"{listing(term_name(t) for t in collinear)}.",
            )
        )
    events = tuple(e.removeprefix("event:") for e in kept if e.startswith("event:"))
    return replace(spec, events=events, terms=tuple(kept)), notices


_TERM_NAMES = {
    "rho": "competitors out of stock",
    "own_low_stock": "own stock low",
    "competitor_price_missing": "no competitor price",
}


def term_name(term: str) -> str:
    """A model term key in words for a message: "elasticity:tvs" -> "own-price elasticity (tvs)"."""
    kind, _, rest = term.partition(":")
    if kind == "elasticity":
        return "own-price elasticity" if rest == "all" else f"own-price elasticity ({rest})"
    if kind == "cross":
        return f"competitor price effect ({rest})"
    if kind == "event":
        return event_label(rest)
    if kind == "dow":
        return f"day of week ({rest})"
    if kind == "season":
        category, _, wave = rest.rpartition(":")
        return f"yearly cycle {wave} ({category})"
    return _TERM_NAMES.get(term, term)


def _categories(ids: tuple[str, ...], products: pd.DataFrame) -> tuple[tuple[str, ...], np.ndarray]:
    """Category per product ('all' when unknown); categories in the product table's order."""
    lookup: dict[str, str] = {}
    order: list[str] = []
    if "category" in products.columns:
        table = products[["product_id", "category"]].dropna(subset=["category"])
        categories = table["category"].astype("str").tolist()
        lookup = dict(zip(table["product_id"].astype("str"), categories, strict=True))
        order = list(dict.fromkeys(categories))
    per_product = [lookup.get(i, DEFAULT_CATEGORY) for i in ids]
    used = set(per_product)
    order = [c for c in order if c in used]
    if DEFAULT_CATEGORY in used and DEFAULT_CATEGORY not in order:
        order.append(DEFAULT_CATEGORY)
    position = {c: k for k, c in enumerate(order)}
    return tuple(order), np.array([position[c] for c in per_product], dtype=np.int64)


def _supported_terms(
    columns: dict[str, np.ndarray], codes: np.ndarray, n_products: int, units: np.ndarray
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Drop rare events, terms whose active rows never sold, then terms that are constant or
    collinear within products. Returns (kept, rare events, never-sold terms, collinear terms).

    A term that is non-zero only on rows with zero sales makes the likelihood keep improving as
    its coefficient goes to minus infinity (*separation*), so it has no finite estimate.

    Collinearity is judged on the *within-product* columns (product means removed), because the
    models have product fixed effects: a column that is constant within every product is
    absorbed by them. A QR decomposition in the given column order flags column j as dependent
    when |R_jj| is tiny relative to the column's norm, so earlier (more important) terms win.
    """
    rare = [
        name
        for name, values in columns.items()
        if name.startswith("event:") and np.count_nonzero(values) < MIN_EVENT_ROWS
    ]
    separated = [
        name
        for name, values in columns.items()
        if name not in rare and np.any(values != 0) and np.all(units[values != 0] == 0)
    ]
    names = [name for name in columns if name not in rare and name not in separated]
    if not names:
        return [], rare, separated, []
    X = np.column_stack([columns[name] for name in names])
    within = X - group_means(codes, X, n_products)[codes]
    norms = np.linalg.norm(within, axis=0)
    r = np.linalg.qr(within / np.where(norms > 0, norms, 1.0), mode="r")
    diag = np.zeros(len(names))
    diag[: min(r.shape)] = np.abs(np.diag(r))
    dependent = (norms < 1e-9 * np.sqrt(len(X))) | (diag < COLLINEARITY_TOL)
    kept = [name for name, bad in zip(names, dependent, strict=True) if not bad]
    dropped = [name for name, bad in zip(names, dependent, strict=True) if bad]
    return kept, rare, separated, dropped


# --------------------------------------------------------------------------- building columns


def build_design(scenario: pd.DataFrame, spec: FeatureSpec) -> Design:
    """The design matrix of a scenario table (columns `models.demand.SCENARIO_COLUMNS`).

    Raises `InvalidInput` for products the spec has not seen. Rows without a competitor price
    get the product's typical competitor gap (and the missing flag when the model has one).
    """
    codes = product_codes(spec, scenario["product_id"].astype("str"))
    columns = _all_columns(scenario, spec, codes=codes)
    missing = [t for t in spec.terms if t not in columns]
    if missing:  # pragma: no cover - a spec always lists columns that _all_columns builds
        raise InvalidInput(
            f"Cannot build the model {plural('term', len(missing))} {listing(missing)} for this "
            "scenario."
        )
    X = (
        np.column_stack([columns[t] for t in spec.terms])
        if spec.terms
        else np.empty((len(scenario), 0))
    )
    return Design(X=X, names=list(spec.terms), product_codes=codes)


def product_codes(spec: FeatureSpec, product_ids: Sequence[str] | pd.Series) -> np.ndarray:
    """Index of each product in `spec.product_ids`; unknown products raise `InvalidInput`."""
    ids = pd.Series(product_ids, dtype="str")
    codes = pd.Index(spec.product_ids).get_indexer(ids)
    if (codes < 0).any():
        unknown = sorted(set(ids[codes < 0]))
        more = len(unknown) - 5
        shown = listing(unknown[:5] + ([count(more, "other")] if more > 0 else []))
        raise InvalidInput(
            f"The model was not fitted on {plural('product', len(unknown))} {shown}: it has no "
            f"data on {'it' if len(unknown) == 1 else 'them'}."
        )
    return codes.astype(np.int64)


def _all_columns(
    scenario: pd.DataFrame, spec: FeatureSpec, *, codes: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Every candidate column the spec allows, by term key (before dropping)."""
    if codes is None:
        codes = product_codes(spec, scenario["product_id"].astype("str"))
    category = spec.category_index[codes]
    columns: dict[str, np.ndarray] = {}

    log_rel_price = np.log(scenario["price"].to_numpy(dtype=float) / spec.ref_price[codes])
    for c, name in enumerate(spec.categories):
        columns[f"elasticity:{name}"] = np.where(category == c, log_rel_price, 0.0)

    if spec.use_competitors:
        q = scenario["competitor_price"].to_numpy(dtype=float)
        has_q = np.isfinite(q) & (q > 0)
        gap = np.where(
            has_q,
            np.log(np.where(has_q, q, 1.0) / spec.ref_price[codes]),
            spec.competitor_gap_fill[codes],
        )
        for c, name in enumerate(spec.categories):
            columns[f"cross:{name}"] = np.where(category == c, gap, 0.0)
        if spec.use_competitor_missing:
            columns["competitor_price_missing"] = (~has_q).astype(float)
        share = scenario["competitor_out_of_stock_share"].to_numpy(dtype=float)
        columns["rho"] = np.where(np.isfinite(share), share, spec.oos_share_fill[codes])

    if spec.use_stock:
        stock = scenario["stock_on_hand"].to_numpy(dtype=float)
        low = (stock > 0) & (stock <= spec.low_stock_threshold[codes])
        columns["own_low_stock"] = low.astype(float)

    days = day_numbers(scenario["date"])
    if spec.events:
        exposure = _exposure(scenario, spec, days)
        for j, key in enumerate(spec.events):
            columns[f"event:{key}"] = exposure[:, j]

    if spec.use_dow:
        dow = weekday(days)
        for d in range(1, 7):
            columns[f"dow:{WEEKDAY_NAMES[d]}"] = (dow == d).astype(float)

    if spec.use_season:
        waves = fourier_terms(days, spec.fourier_order)
        for c, name in enumerate(spec.categories):
            in_c = category == c
            for j, wave in enumerate(fourier_names(spec.fourier_order)):
                columns[f"season:{name}:{wave}"] = np.where(in_c, waves[:, j], 0.0)
    return columns


def _exposure(scenario: pd.DataFrame, spec: FeatureSpec, days: np.ndarray) -> np.ndarray:
    """Event exposure: event days from the scenario's `events` column (so what-if scenarios can
    add or remove events), build-up ramps from the stored calendar. Weekly rows average the
    seven daily exposures from the calendar; an event listed for a week the calendar does not
    know counts as covering the whole week."""
    keys = list(spec.events)
    listed = listed_matrix(scenario["events"], keys)
    if spec.frequency == "weekly":
        weekly = weekly_event_exposure(days, spec.calendar, keys)
        return np.where(listed & (weekly == 0), 1.0, weekly)
    return event_exposure(days, spec.calendar, keys, listed=listed)


# --------------------------------------------------------------------------- group helpers


def group_matrix(codes: np.ndarray, n_groups: int) -> sp.csr_matrix:
    """Sparse (groups x rows) indicator matrix: `group_matrix(codes, G) @ values` sums by group."""
    n = len(codes)
    return sp.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(n_groups, n))


def group_sums(codes: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    return np.asarray(group_matrix(codes, n_groups) @ values)


def group_means(codes: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    sums = group_sums(codes, values, n_groups)
    shape = (-1,) + (1,) * (sums.ndim - 1)
    return sums / np.maximum(counts, 1.0).reshape(shape)
