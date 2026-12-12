"""What the what-if engine and the optimiser know about a product and a scenario window.

- `select_model`: which fitted `DemandModel` to use;
- `product_histories` / `product_facts`: the product's history as a scenario table, its catalogue
  facts and the range of prices it was actually sold at;
- `resolve_window`: the scenario's dates and the calendar's events on them;
- `latest_inputs` / `baseline_scenario`: the "no change" inputs as of the window start;
- `scenario_table`: many scenarios × candidate prices as one table in the shared format of
  `models.demand`, so a model predicts all of them in one vectorised call;
- `Units` and the notice helpers: every user-facing sentence writes prices in the dataset's own
  unit ("₾1,450.00", "0.80 of the list price"), counts with their plurals and dates as "8 Oct
  2025" (`pricelab.text`).

Conventions. Inside this package a missing input is `None` in Python objects and `NaN` in
tables (the scenario-table convention). A scenario covers `n` *periods*: days for daily data,
weeks for weekly data.

Unit cost. A history row's cost is `own_sales.cost`, or the products table's `unit_cost` where
the row has none (`models.demand.scenario_from_history`). A product's unit cost is the cost on
its latest row that has one: before the window start for a scenario (`latest_inputs`), over the
whole history for the product's facts (`product_facts`). With the default window (the day after
the data ends) the two are the same number, which is also the Overview page's unit cost; a
start date inside the data uses the cost known at that date.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from pricelab import text
from pricelab.errors import AnalysisNotReady, InvalidInput, NotFound
from pricelab.models.demand import SCENARIO_COLUMNS, DemandModel, scenario_from_history
from pricelab.models.forward import DriversFit
from pricelab.retail_calendar import EVENTS, build_calendar, event_label
from pricelab.schema import (
    Dataset,
    ModelId,
    Notice,
    PriceRange,
    PriceUnit,
    ProductInfo,
    ResolvedScenario,
)

INPUT_COLUMNS: tuple[str, ...] = (
    "price",
    "original_price",
    "competitor_price",
    "competitor_out_of_stock_share",
    "stock_on_hand",
    "cost",
)
"""Scenario inputs whose latest observed value forms the baseline."""

DISCOUNT_TOLERANCE = 1e-9
"""A row counts as discounted when price < original_price · (1 − tolerance)."""


# --------------------------------------------------------------------------- text


@dataclass(frozen=True)
class Units:
    """How the dataset's prices and periods read in a sentence."""

    price_unit: PriceUnit = "currency"
    currency: str | None = None
    period: str = "day"
    """The data's period in words: day (daily data) or week (weekly data)."""

    @classmethod
    def of(cls, dataset: Dataset) -> Units:
        period = "week" if dataset.frequency == "weekly" else "day"
        return cls(price_unit=dataset.price_unit, currency=dataset.currency, period=period)

    def money(self, value: float) -> str:
        """ "₾1,450.00", "1,450.00 CHF", "0.80 of the list price"."""
        return text.money(value, self.price_unit, self.currency)

    def money_range(self, lo: float, hi: float) -> str:
        """ "₾1,475.00 to ₾2,470.00", "0.60 to 1.00 of the list price"."""
        return text.money_range(lo, hi, self.price_unit, self.currency)

    def periods(self, n: float) -> str:
        """ "1 day", "12 days" (or weeks)."""
        return text.count(n, self.period)


def signed_pct(value: float) -> str:
    """A percentage with its sign: "+20%", "-15%", "+2.5%"."""
    sign = "+" if value > 0 else ("-" if value < 0 else "")
    return f"{sign}{text.number(abs(value))}%"


# --------------------------------------------------------------------------- model


def select_model(fit: DriversFit, model_id: ModelId | None) -> tuple[ModelId, DemandModel]:
    """The requested fitted model, or the primary one when `model_id` is None.

    Errors: an explicitly requested model that was not fitted (skipped, failed or not requested
    in the Drivers run) is a problem with the *request*, so it raises `InvalidInput` and names
    the models that are available. A primary model missing from the fit means the stored fit is
    incomplete or stale, which re-running Drivers fixes: `AnalysisNotReady`.
    """
    chosen: ModelId = model_id or fit.result.primary_model_id
    model = fit.models.get(chosen)
    if model is None:
        if model_id is None:
            raise AnalysisNotReady(
                f"The primary drivers model {chosen} is missing from the fitted results; "
                "run the Drivers analysis again."
            )
        status = next((m for m in fit.result.models if m.model_id == chosen), None)
        if status is None:
            what = "was not requested in the Drivers run"
        else:
            what = {"skipped": "was skipped", "failed": "failed"}.get(
                status.status, "cannot be used"
            )
            if status.status_reason:
                what += f" ({status.status_reason.rstrip('.')})"
        available = (
            f"Fitted models: {text.listing(sorted(fit.models))}."
            if fit.models
            else "No model was fitted."
        )
        raise InvalidInput(f"Model {chosen} {what}. {available}")
    if not isinstance(model, DemandModel):
        raise InvalidInput(f"Model {chosen} cannot predict demand for new scenarios.")
    return chosen, model


def own_elasticity(model: DemandModel, product_id: str) -> float:
    """The model's own-price elasticity for a product, as a plain float."""
    value = float(np.asarray(model.elasticity(product_id), dtype=float).reshape(-1)[0])
    if not np.isfinite(value):
        raise InvalidInput(f"The model has no own-price elasticity for product {product_id}.")
    return value


# --------------------------------------------------------------------------- products


def require_product(dataset: Dataset, product_id: str) -> None:
    """Raise `NotFound` unless the product has rows in `own_sales`."""
    if not (dataset.own_sales["product_id"].astype("str") == product_id).any():
        raise NotFound(f"Product {product_id} is not in the dataset {dataset.name!r}.")


def product_histories(dataset: Dataset, product_ids: Sequence[str] | None = None) -> pd.DataFrame:
    """`scenario_from_history` restricted to some products (all when None), sorted by date.

    Filtering the tables first keeps a single-product what-if fast on a large dataset.
    """
    if product_ids is not None:
        wanted = set(product_ids)
        sales = dataset.own_sales
        competitors = dataset.competitor_prices
        dataset = dataclasses.replace(
            dataset,
            own_sales=sales.loc[sales["product_id"].astype("str").isin(wanted)],
            competitor_prices=(
                competitors.loc[competitors["product_id"].astype("str").isin(wanted)]
                if competitors is not None
                else None
            ),
        )
    history = scenario_from_history(dataset)
    return history.sort_values(["product_id", "date"], kind="stable", ignore_index=True)


def product_facts(dataset: Dataset, history: pd.DataFrame) -> dict[str, ProductInfo]:
    """Catalogue facts and history statistics for every product in `history`."""
    by_product = history.groupby("product_id", sort=True)
    stats = by_product.agg(
        n_periods=("price", "size"),
        mean_price=("price", "mean"),
        mean_units=("units_sold", "mean"),
    )
    discounted = history["price"] < history["original_price"] * (1.0 - DISCOUNT_TOLERANCE)
    stats["discount_frequency"] = discounted.groupby(history["product_id"]).mean()
    stats["stockout_rate"] = history["stockout"].astype(float).groupby(history["product_id"]).mean()
    stats["unit_cost"] = by_product["cost"].last()  # last non-missing cost
    has_stock = _has_stock_info(dataset)

    catalogue = dataset.products.copy()
    catalogue["product_id"] = catalogue["product_id"].astype("str")
    catalogue = catalogue.drop_duplicates("product_id").set_index("product_id")

    def text(pid: str, column: str, default: str | None) -> str | None:
        if column in catalogue.columns and pid in catalogue.index:
            value = catalogue.at[pid, column]
            if pd.notna(value) and str(value).strip():
                return str(value)
        return default

    facts: dict[str, ProductInfo] = {}
    for pid, row in stats.iterrows():  # one iteration per product, not per data row
        pid = str(pid)
        facts[pid] = ProductInfo(
            product_id=pid,
            name=text(pid, "name", pid) or pid,
            category=text(pid, "category", "all") or "all",
            brand=text(pid, "brand", None),
            unit_cost=_float_or_none(row["unit_cost"]),
            n_periods=int(row["n_periods"]),
            mean_price=float(row["mean_price"]),
            mean_units=float(row["mean_units"]),
            discount_frequency=float(row["discount_frequency"]),
            stockout_rate=float(row["stockout_rate"]) if has_stock.get(pid, False) else None,
        )
    return facts


def observed_price_ranges(history: pd.DataFrame) -> dict[str, PriceRange]:
    """The lowest and highest selling price each product was observed at."""
    bounds = history.groupby("product_id", sort=True)["price"].agg(["min", "max"])
    return {
        str(pid): PriceRange(min=float(row["min"]), max=float(row["max"]))
        for pid, row in bounds.iterrows()
    }


def _has_stock_info(dataset: Dataset) -> dict[str, bool]:
    sales = dataset.own_sales
    known = pd.Series(False, index=sales.index)
    for column in ("stock_on_hand", "stockout"):
        if column in sales.columns:
            known |= sales[column].notna()
    return known.groupby(sales["product_id"].astype("str")).any().to_dict()


# --------------------------------------------------------------------------- window


@dataclass(frozen=True)
class Window:
    """The scenario's periods and the calendar's events in each of them."""

    dates: pd.DatetimeIndex
    """First day of each period."""
    period_days: int
    """1 for daily data, 7 for weekly data."""
    calendar_events: tuple[tuple[str, ...], ...]
    """Per period, the sorted event keys the calendar has on any of its days."""

    @property
    def start(self) -> pd.Timestamp:
        return self.dates[0]

    @property
    def days(self) -> int:
        return len(self.dates) * self.period_days

    @property
    def event_keys(self) -> tuple[str, ...]:
        return tuple(sorted({key for period in self.calendar_events for key in period}))


def resolve_window(
    dataset: Dataset, start_date: date | None, days: int
) -> tuple[Window, list[Notice]]:
    """The scenario window: `days` days from `start_date` (default: the day after the data ends).

    Weekly data predicts per week, so the window becomes round(days / 7) weeks (at least one).
    Events come from the dataset's calendar. That calendar usually ends with the data, so for
    days after both, the built-in Georgian calendar fills in the event keys the dataset's
    calendar uses (and only those: the model has no effect for other keys anyway).
    """
    notices: list[Notice] = []
    period_days = 7 if dataset.frequency == "weekly" else 1
    n_periods = max(1, round(days / 7)) if period_days == 7 else days
    data_end = pd.Timestamp(dataset.date_range[1]).normalize()
    start = (
        pd.Timestamp(start_date)
        if start_date is not None
        else data_end + pd.Timedelta(days=period_days)
    )
    dates = pd.DatetimeIndex(
        start + pd.to_timedelta(np.arange(n_periods) * period_days, unit="D")
    ).astype("datetime64[ns]")
    if period_days == 7:
        notices.append(
            Notice(
                level="info",
                code="weekly_periods",
                message=f"The data is weekly, so the scenario covers "
                f"{text.count(n_periods, 'whole week')}.",
            )
        )

    last_day = dates[-1] + pd.Timedelta(days=period_days - 1)
    day_events, covered_until = _calendar_days(dataset, dates[0], last_day, data_end)
    if covered_until is not None:
        notices.append(
            Notice(
                level="info",
                code="calendar_extended",
                message=f"The scenario runs past the dataset's calendar, which ends on "
                f"{text.day(covered_until)}; its events after that come from the built-in "
                "Georgian calendar.",
            )
        )
    calendar_events = tuple(_keys_in_span(day_events, period, period_days) for period in dates)
    return Window(dates=dates, period_days=period_days, calendar_events=calendar_events), notices


def _keys_in_span(
    day_events: dict[pd.Timestamp, tuple[str, ...]], first: pd.Timestamp, n_days: int
) -> tuple[str, ...]:
    """The sorted event keys active on any of the `n_days` days from `first`."""
    keys: set[str] = set()
    for offset in range(n_days):
        keys.update(day_events.get(first + pd.Timedelta(days=offset), ()))
    return tuple(sorted(keys))


def _calendar_days(
    dataset: Dataset, first: pd.Timestamp, last: pd.Timestamp, data_end: pd.Timestamp
) -> tuple[dict[pd.Timestamp, tuple[str, ...]], pd.Timestamp | None]:
    """Event keys per day in [first, last], and the dataset calendar's last covered day when
    the built-in calendar filled in events after it (None when it did not)."""
    calendar = dataset.calendar
    lookup: dict[pd.Timestamp, set[str]] = {}
    if len(calendar):
        dates = pd.to_datetime(calendar["date"]).dt.normalize()
        in_window = calendar.loc[dates.between(first, last)]
        for day, key in zip(
            pd.to_datetime(in_window["date"]).dt.normalize(),
            in_window["event"].astype("str"),
            strict=True,
        ):
            lookup.setdefault(day, set()).add(key)
        covered_until = max(data_end, dates.max())
        known = set(calendar["event"].astype("str")) & set(EVENTS)
    else:
        covered_until, known = last, set()

    extended = False
    if last > covered_until and known:
        gap_start = max(first, covered_until + pd.Timedelta(days=1))
        builtin = build_calendar(gap_start.date(), last.date())
        builtin = builtin.loc[builtin["event"].isin(sorted(known))]
        for day, key in zip(builtin["date"], builtin["event"].astype("str"), strict=True):
            lookup.setdefault(pd.Timestamp(day).normalize(), set()).add(key)
            extended = True
    days = {day: tuple(sorted(keys)) for day, keys in lookup.items()}
    return days, (covered_until if extended else None)


def events_without_effect(model: DemandModel, events: Sequence[str]) -> list[str]:
    """The events a model has no estimated effect for, so they cannot change its prediction.

    A fitted model drops an event it saw too rarely in the training data (and the naive M0 has
    no events at all). Its effects are named `event:<key>` (the contract's term keys), so an
    event without such a parameter is silently ignored by `predict_mean`.
    """
    estimated = {
        name.removeprefix("event:") for name in model.param_names if name.startswith("event:")
    }
    return sorted(set(events) - estimated)


def known_event_keys(dataset: Dataset) -> set[str]:
    """Event keys a request may name: the dataset calendar's and the built-in ones."""
    keys = set(EVENTS)
    if len(dataset.calendar):
        keys |= set(dataset.calendar["event"].astype("str"))
    return keys


def events_per_period(
    window: Window, chosen: Sequence[str] | None, known: set[str]
) -> tuple[tuple[str, ...], ...]:
    """The active events of each period, given the request's event list.

    - None: the calendar's events, each on its own days.
    - A list: a listed event that the calendar has in the window keeps its calendar days; a
      listed event the calendar does not have in the window is switched on for every period;
      a calendar event that is not listed is switched off. So sending back the union that the
      baseline echoes reproduces the baseline exactly, and [] means no events at all.
    """
    if chosen is None:
        return window.calendar_events
    unknown = sorted(set(chosen) - known)
    if unknown:
        raise InvalidInput(
            f"Unknown {text.plural('event', len(unknown))}: {text.listing(unknown)}. "
            f"Known events: {', '.join(sorted(known))}."
        )
    wanted = set(chosen)
    added = wanted - set(window.event_keys)
    return tuple(tuple(sorted((set(period) & wanted) | added)) for period in window.calendar_events)


# --------------------------------------------------------------------------- scenarios


@dataclass(frozen=True)
class Scenario:
    """One product under one set of conditions, for every period of a window."""

    product_id: str
    price: float
    original_price: float
    competitor_price: float | None
    competitor_out_of_stock_share: float | None
    stock_on_hand: float | None
    """Stock at the start of the window; caps total sales. None: unknown, no cap."""
    unit_cost: float | None
    period_events: tuple[tuple[str, ...], ...]

    @property
    def discount_depth(self) -> float:
        return max(0.0, 1.0 - self.price / self.original_price)

    def resolved(self, window: Window) -> ResolvedScenario:
        return ResolvedScenario(
            product_id=self.product_id,
            start_date=window.start.date(),
            days=window.days,
            price=self.price,
            original_price=self.original_price,
            discount_depth=self.discount_depth,
            competitor_price=self.competitor_price,
            competitor_out_of_stock_share=self.competitor_out_of_stock_share,
            stock_on_hand=self.stock_on_hand,
            events=sorted({key for period in self.period_events for key in period}),
            unit_cost=self.unit_cost,
        )


def latest_inputs(history: pd.DataFrame, before: pd.Timestamp) -> pd.DataFrame:
    """Per product, the last non-missing value of each input column on periods before `before`.

    Index: product_id. Columns: `INPUT_COLUMNS` and `date` (the product's last period before
    `before`). Products without any period before `before` are absent.

    Stock is carried over: the returned `stock_on_hand` is the stock *left after* the period,
    max(stock_on_hand − units_sold, 0). The data's `stock_on_hand` is the stock at the *start*
    of a period, before its sales, and the scenario window begins after that period, so using
    it directly would count the last period's sales twice (and a product that sold out on its
    last day would look stocked). Deliveries that arrive later are unknown and not added: the
    window assumes no replenishment. Where the units sold are unknown, the starting stock is
    used as it is.
    """
    columns = ["product_id", "date", *INPUT_COLUMNS]
    past = history.loc[history["date"] < before]
    if "units_sold" in past.columns:
        stock, sold = past["stock_on_hand"], past["units_sold"]
        left = np.where(sold.notna(), (stock - sold).clip(lower=0.0), stock)  # NaN stays NaN
        past = past.assign(stock_on_hand=left)
    return past[columns].sort_values("date", kind="stable").groupby("product_id", sort=True).last()


def baseline_scenario(
    product_id: str, latest: pd.Series, window: Window
) -> tuple[Scenario, list[Notice]]:
    """The "no change" scenario: the latest observed inputs, the calendar's events.

    Stock: the stock left after the latest period with a known stock (see `latest_inputs`).
    No stock left would make every baseline sell nothing, which says more about the timing of
    the next delivery than about the coming week, so it is treated as unknown (no cap) with a
    warning; the user can enter a stock.
    """
    notices: list[Notice] = []
    stock = _float_or_none(latest["stock_on_hand"])
    if stock is not None and stock <= 0:
        stock = None
        period = "week" if window.period_days == 7 else "day"
        last = f" ({text.day(latest['date'])})" if "date" in latest.index else ""
        notices.append(
            Notice(
                level="warning",
                code="baseline_stock_zero",
                message=f"The product had no stock left after its last {period} before the "
                f"scenario{last}, so the baseline assumes it is restocked and applies no stock "
                "cap. Enter a stock level to apply one.",
            )
        )
    price = float(latest["price"])
    original = _float_or_none(latest["original_price"])
    scenario = Scenario(
        product_id=product_id,
        price=price,
        original_price=max(original if original is not None else price, price),
        competitor_price=_float_or_none(latest["competitor_price"]),
        competitor_out_of_stock_share=_float_or_none(latest["competitor_out_of_stock_share"]),
        stock_on_hand=stock,
        unit_cost=_float_or_none(latest["cost"]),
        period_events=window.calendar_events,
    )
    return scenario, notices


def scenario_table(
    window: Window, scenarios: Sequence[Scenario], prices: np.ndarray | None = None
) -> pd.DataFrame:
    """Every scenario × candidate price × period as one scenario table.

    `prices` has shape (S, G): G candidate selling prices per scenario (None: each scenario's
    own price, G = 1). Rows are ordered scenario-major, then price, then period, so a model's
    prediction reshapes to (..., S, G, T). The list price is raised to the selling price where
    a candidate exceeds it: a shop does not sell above its own list price.
    """
    n_scen, n_periods = len(scenarios), len(window.dates)
    if prices is None:
        prices = np.array([[s.price] for s in scenarios], dtype=float)
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2 or prices.shape[0] != n_scen:
        raise ValueError(f"prices must have shape ({n_scen}, G), got {prices.shape}")
    n_prices = prices.shape[1]
    per_scenario = n_prices * n_periods

    def column(values: Sequence[float | None]) -> np.ndarray:
        as_float = np.array([np.nan if v is None else v for v in values], dtype=float)
        return np.repeat(as_float, per_scenario)

    price = np.repeat(prices.reshape(-1), n_periods)
    events = np.empty((n_scen, n_periods), dtype=object)
    for i, scenario in enumerate(scenarios):  # S × T small tuples, not data rows
        if len(scenario.period_events) != n_periods:
            raise ValueError("a scenario's period_events must match the window length")
        for t, keys in enumerate(scenario.period_events):
            events[i, t] = keys
    scen_index = np.repeat(np.arange(n_scen), per_scenario)
    period_index = np.tile(np.arange(n_periods), n_scen * n_prices)

    table = pd.DataFrame(
        {
            "date": np.tile(window.dates.to_numpy(), n_scen * n_prices),
            "product_id": pd.array(
                np.repeat([s.product_id for s in scenarios], per_scenario), dtype="str"
            ),
            "price": price,
            "original_price": np.maximum(column([s.original_price for s in scenarios]), price),
            "competitor_price": column([s.competitor_price for s in scenarios]),
            "competitor_out_of_stock_share": column(
                [s.competitor_out_of_stock_share for s in scenarios]
            ),
            "stock_on_hand": column([s.stock_on_hand for s in scenarios]),
            "cost": column([s.unit_cost for s in scenarios]),
            "events": pd.Series(events[scen_index, period_index], dtype=object),
        }
    )
    return table[list(SCENARIO_COLUMNS)]


# --------------------------------------------------------------------------- notices


def event_notice(events: Sequence[str], chosen: bool) -> Notice | None:
    """An info notice naming the events active in a scenario (None when there are none)."""
    if not events:
        return None
    labels = text.listing([event_label(key) for key in sorted(events)])
    source = "as chosen" if chosen else "from the calendar"
    return Notice(
        level="info",
        code="event_in_scenario",
        message=f"The scenario includes {labels}, {source}.",
    )


def price_support(history: pd.DataFrame, price: float, band: float = 0.05) -> int:
    """How many observed periods had a selling price within ±`band` of `price`."""
    observed = history["price"].to_numpy(dtype=float)
    return int(np.count_nonzero(np.abs(observed / price - 1.0) <= band))


def extrapolation_notice(
    price: float, observed: PriceRange, support: int, what: str, units: Units
) -> Notice | None:
    """A warning when `price` lies outside the observed range, info when it is barely covered."""
    if price < observed.min * (1 - 1e-9) or price > observed.max * (1 + 1e-9):
        side = "above" if price > observed.max else "below"
        return Notice(
            level="warning",
            code="extrapolation",
            message=f"The {what}, {units.money(price)}, is {side} every price seen in the data "
            f"({units.money_range(observed.min, observed.max)}), so the model extrapolates "
            "there.",
        )
    if support < 5:
        if support == 0:
            evidence = f"No {units.period} in the data had"
        else:
            evidence = f"Only {units.periods(support)} in the data had"
        return Notice(
            level="warning" if support == 0 else "info",
            code="thin_price_support",
            message=f"{evidence} a price within 5% of the {what}, {units.money(price)}, so the "
            "estimate there rests on little evidence.",
        )
    return None


def cost_from_request_notice(units: Units, cost: float, baseline: str) -> Notice:
    """Info: the data has no unit cost, so the entered one also sets the `baseline`'s profit."""
    return Notice(
        level="info",
        code="cost_from_request",
        message=f"The data has no unit cost for this product, so the entered cost, "
        f"{units.money(cost)}, is used for {baseline} too.",
    )


def stock_from_request_notice(stock: float, sold_out: bool, baseline: str) -> Notice:
    """Info: the data has no usable stock, so the entered stock also caps the `baseline`.

    `sold_out`: the data has stock, but none was left after the last period (the baseline
    would otherwise assume a restock and apply no cap).
    """
    why = (
        "The data shows no stock left when the scenario starts"
        if sold_out
        else "The data has no stock level for this product"
    )
    return Notice(
        level="info",
        code="stock_from_request",
        message=f"{why}, so the entered stock of {text.count(stock, 'unit')} caps {baseline} "
        "too: the change then shows the effect of the other inputs, not of the cap itself.",
    )


def _float_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)
