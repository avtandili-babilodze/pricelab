"""The market simulator: demand with known parameters, prices, stock and competitors (PLAN 6).

Demand of our shop for product i (category c) on day t:

    log λ_it = α_i + s_dow(t) + s_c(t) + Σ_e h_e · E_e(t)
               + ε_c · log(p_it / p̄_i) + κ_c · log(q_it / p̄_i) + ρ · share_oos_it + u_it

    u_it = φ · u_i,t-1 + η_it,   η_it ~ N(0, σ²)              (AR(1) demand shock)
    demand_it ~ NegBin(mean λ_it, size θ)                     (variance λ + λ²/θ)
    sales_it  = min(demand_it, stock_it)                      (censoring by stockouts)

with α_i = log(base demand), s_c(t) = A_c cos(2π (t - t_c) / 365.25) the category's yearly
cycle, E_e(t) the event exposure with build-up (`features.calendar`), p̄_i the product's
typical list price, q_it the cheapest in-stock competitor price, and share_oos_it the share of
competitors out of stock. The negative binomial is drawn as a gamma-Poisson mixture:
G ~ Gamma(θ, 1/θ), demand ~ Poisson(λ · G).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from pricelab.features.calendar import (
    DAYS_PER_YEAR,
    EventCalendar,
    day_numbers,
    event_exposure,
    weekday,
)
from pricelab.progress import ProgressFn, noop_progress
from pricelab.retail_calendar import build_calendar
from pricelab.schema import Dataset, SimulationConfig, SimulationTruth
from pricelab.sim import defaults
from pricelab.sim.catalogue import Catalogue, build_catalogue
from pricelab.sim.pricing import (
    CompetitorPrices,
    OwnPrices,
    cheapest_in_stock,
    competitor_prices,
    event_windows,
    own_prices,
)
from pricelab.sim.stock import simulate_stock
from pricelab.text import count, day, percent

_STREAMS = ("catalogue", "season", "shock", "own_prices", "competitors", "demand", "stock")
"""Independent random streams (SeedSequence.spawn), so changing one part of the simulator does
not reshuffle the random numbers of the others."""


def simulate_market(
    config: SimulationConfig,
    *,
    dataset_id: str,
    name: str = "Simulated market",
    progress: ProgressFn = noop_progress,
) -> Dataset:
    """Simulate a market and return it as a `Dataset` with `source="simulated"`.

    The dataset has all four tables (competitor_prices is None when the config has no
    competitors), `truth` with every true parameter, and `true_demand` with the demand before
    the stock cap. The same config (including the seed) always gives identical tables.
    """
    rng = dict(
        zip(
            _STREAMS,
            (np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(7)),
            strict=True,
        )
    )
    progress(0.0, "Creating the product catalogue")
    catalogue = build_catalogue(config, rng["catalogue"])
    first = pd.Timestamp(config.start_date)
    dates = pd.date_range(first, periods=config.n_days, freq="D")
    last = dates[-1].date()
    days = day_numbers(dates)
    n_days, n = config.n_days, catalogue.n_products

    progress(0.05, "Building the calendar and seasonality")
    sim_calendar = build_calendar(
        config.start_date, last + timedelta(days=defaults.CALENDAR_LOOKAHEAD_DAYS)
    )
    events = EventCalendar.from_table(sim_calendar)
    exposure = event_exposure(days, events, events.keys)
    used = [k for j, k in enumerate(events.keys) if exposure[:, j].any()]
    exposure = exposure[:, [events.keys.index(k) for k in used]]
    lifts = {k: defaults.EVENT_LIFTS.get(k, 0.0) * config.holiday_strength for k in used}
    season_coef = _season_coefficients(catalogue, rng["season"])

    progress(0.15, "Drawing demand shocks")
    shock = _ar1_shocks(rng["shock"], n_days, n, config.demand_shock_ar, config.demand_shock_sd)

    progress(0.25, "Setting our prices")
    windows = event_windows(sim_calendar, first, set(defaults.SEASONAL_DISCOUNTS))
    own = own_prices(
        rng["own_prices"],
        catalogue,
        n_days,
        windows,
        shock,
        cost_shock_sd=config.cost_shock_sd,
        price_reaction=defaults.PRICE_REACTION * config.price_endogeneity,
    )

    progress(0.4, "Simulating competitors")
    comps = (
        competitor_prices(rng["competitors"], catalogue, n_days, windows, config.competitors)
        if config.competitors
        else None
    )

    progress(0.55, "Drawing demand")
    log_mean = _log_expected_demand(
        config, catalogue, days, exposure, list(lifts.values()), season_coef, own, comps, shock
    )
    expected = np.exp(log_mean)
    gamma = rng["demand"].gamma(config.dispersion, 1.0 / config.dispersion, expected.shape)
    demand = rng["demand"].poisson(expected * gamma).astype(float)

    progress(0.7, "Running the stock policy")
    bulk_units = np.where(
        own.bulk_starts,
        np.ceil(
            catalogue.base_demand * rng["stock"].uniform(*defaults.BULK_DAYS_OF_DEMAND, (n_days, n))
        ),
        0.0,
    )
    stock = simulate_stock(
        rng["stock"], demand, catalogue.base_demand, bulk_units, config.stockout_level
    )

    progress(0.85, "Assembling the tables")
    own_sales = _own_sales_table(dates, catalogue, own, stock.sales, stock.stock_on_hand)
    truth = _truth(config, lifts, season_coef, comps)
    dataset = Dataset(
        id=dataset_id,
        name=name,
        source="simulated",
        created_at=datetime.now(UTC),
        own_sales=own_sales,
        products=_products_table(catalogue),
        calendar=build_calendar(config.start_date, last),
        competitor_prices=_competitor_table(dates, catalogue, comps) if comps else None,
        frequency="daily",
        currency="GEL",
        truth=truth,
        true_demand=pd.DataFrame(
            {
                "date": np.repeat(dates.to_numpy(), n),
                "product_id": pd.Series(np.tile(catalogue.product_ids, n_days), dtype="str"),
                "expected_demand": expected.ravel(),
                "demand": demand.ravel(),
            }
        ),
        notes=_notes(config, catalogue, own_sales, comps),
    )
    dataset.check()
    progress(1.0, "Market simulated")
    return dataset


# --------------------------------------------------------------------------- demand pieces


def _ar1_shocks(rng: np.random.Generator, n_days: int, n: int, phi: float, sd: float) -> np.ndarray:
    """u_t = φ u_{t-1} + η_t, started from the stationary distribution N(0, σ² / (1 - φ²))."""
    innovations = rng.normal(0.0, sd, (n_days, n))
    innovations[0] /= np.sqrt(1.0 - phi**2)
    return lfilter([1.0], [1.0, -phi], innovations, axis=0)


def _season_coefficients(catalogue: Catalogue, rng: np.random.Generator) -> np.ndarray:
    """Per category, the (sin1, cos1) coefficients of A_c cos(2π (t - t_c) / 365.25).

    Summer categories (air conditioners) peak in mid-July with a large amplitude; the others get
    a random small amplitude and peak day.
    """
    coefficients = np.zeros((len(catalogue.categories), 2))
    for c, name in enumerate(catalogue.categories):
        amplitude = rng.uniform(*defaults.SEASON_AMPLITUDE)
        peak = rng.uniform(0.0, DAYS_PER_YEAR)
        if any(word in name.lower() for word in defaults.SUMMER_KEYWORDS):
            amplitude, peak = defaults.SUMMER_CATEGORY_AMPLITUDE, defaults.SUMMER_PEAK_DAY_OF_YEAR
        peak_day = day_numbers(
            np.array([np.datetime64(date(2000, 1, 1)) + np.timedelta64(int(peak), "D")])
        )[0]
        phase = 2.0 * np.pi * peak_day / DAYS_PER_YEAR
        coefficients[c] = amplitude * np.sin(phase), amplitude * np.cos(phase)
    return coefficients


def _log_expected_demand(
    config: SimulationConfig,
    catalogue: Catalogue,
    days: np.ndarray,
    exposure: np.ndarray,
    lifts: list[float],
    season_coef: np.ndarray,
    own: OwnPrices,
    comps: CompetitorPrices | None,
    shock: np.ndarray,
) -> np.ndarray:
    """log λ_it, shape (days, products): the demand equation in the module docstring."""
    cat = catalogue.category_index
    elasticity = np.array([c.elasticity for c in config.categories])[cat]
    angle = 2.0 * np.pi * days / DAYS_PER_YEAR
    season = (
        np.sin(angle)[:, None] * season_coef[cat, 0] + np.cos(angle)[:, None] * season_coef[cat, 1]
    )
    dow = np.asarray(defaults.DAY_OF_WEEK)[weekday(days)]
    log_mean = (
        np.log(catalogue.base_demand)[None, :]
        + dow[:, None]
        + season
        + (exposure @ np.asarray(lifts, dtype=float))[:, None]
        + elasticity * np.log(own.price / catalogue.list_price)
        + shock
    )
    if comps is not None:
        q, share = cheapest_in_stock(comps)
        cross = np.array([c.cross_elasticity for c in config.categories])[cat]
        log_mean += cross * np.log(q / catalogue.list_price)
        log_mean += config.competitor_stockout_effect * share
    return log_mean


# --------------------------------------------------------------------------- tables


def _own_sales_table(
    dates: pd.DatetimeIndex,
    catalogue: Catalogue,
    own: OwnPrices,
    sales: np.ndarray,
    stock_on_hand: np.ndarray,
) -> pd.DataFrame:
    n_days, n = sales.shape
    return pd.DataFrame(
        {
            "date": np.repeat(dates.to_numpy(), n),
            "product_id": pd.Series(np.tile(catalogue.product_ids, n_days), dtype="str"),
            "units_sold": sales.ravel(),
            "price": own.price.ravel(),
            "original_price": own.regular.ravel(),
            "stock_on_hand": stock_on_hand.ravel(),
            "cost": own.cost.ravel(),
            "stockout": (sales >= stock_on_hand).ravel(),
        }
    )


def _products_table(catalogue: Catalogue) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_id": pd.Series(catalogue.product_ids, dtype="str"),
            "category": pd.Series(
                np.asarray(catalogue.categories, dtype=object)[catalogue.category_index],
                dtype="str",
            ),
            "brand": pd.Series(catalogue.brands, dtype="str"),
            "name": pd.Series(catalogue.names, dtype="str"),
            "unit_cost": catalogue.base_cost,
        }
    )


def _competitor_table(
    dates: pd.DatetimeIndex, catalogue: Catalogue, comps: CompetitorPrices
) -> pd.DataFrame:
    k, n_days, n = comps.price.shape

    # (competitors, days, products) -> rows ordered by date, competitor, product.
    def flat(values: np.ndarray) -> np.ndarray:
        return np.transpose(values, (1, 0, 2)).ravel()

    return pd.DataFrame(
        {
            "date": np.repeat(dates.to_numpy(), k * n),
            "competitor": pd.Series(np.tile(np.repeat(comps.names, n), n_days), dtype="str"),
            "product_id": pd.Series(np.tile(catalogue.product_ids, n_days * k), dtype="str"),
            "price": flat(comps.price),
            "original_price": flat(comps.regular),
            "in_stock": flat(comps.in_stock),
        }
    )


# --------------------------------------------------------------------------- truth and notes


def _truth(
    config: SimulationConfig,
    lifts: dict[str, float],
    season_coef: np.ndarray,
    comps: CompetitorPrices | None,
) -> SimulationTruth:
    extra: dict[str, float] = {
        "own_low_stock": defaults.OWN_LOW_STOCK_EFFECT,
        "price_reaction": defaults.PRICE_REACTION * config.price_endogeneity,
        "cost_pass_through": defaults.COST_PASS_THROUGH,
    }
    for c, category in enumerate(config.categories):
        extra[f"season:{category.name}:sin1"] = float(season_coef[c, 0])
        extra[f"season:{category.name}:cos1"] = float(season_coef[c, 1])
    notes = [
        "Log-scale effects: an event lift h multiplies expected demand by exp(h) at equal prices.",
        "Elasticities apply to log(price / typical list price); cross effects to "
        "log(cheapest in-stock competitor price / typical list price).",
        f"Our regular price moves by {defaults.COST_PASS_THROUGH:g} x the log supplier-cost "
        f"shock and by {defaults.PRICE_REACTION * config.price_endogeneity:g} x the demand "
        "shock u (the endogeneity).",
        "Competitors do not react to our prices: followers copy the leaders' discounts with a "
        "lag, leaders discount ahead of the big events.",
    ]
    if comps is None:
        notes.append("No competitors: the cross-price and competitor-stockout terms do not apply.")
    else:
        notes.extend(
            f"{name} discounts {count(days, 'day')} before big events (leader)."
            for name, days in comps.lead_days.items()
        )
        notes.extend(
            f"{name} copies the leaders' discounts after {count(days, 'day')} (follower)."
            for name, days in comps.lag_days.items()
        )
    return SimulationTruth(
        config=config,
        elasticity={c.name: c.elasticity for c in config.categories},
        cross_elasticity={c.name: c.cross_elasticity for c in config.categories}
        if comps is not None
        else {},
        event_lifts=lifts,
        competitor_stockout_effect=config.competitor_stockout_effect,
        dispersion=config.dispersion,
        demand_shock_ar=config.demand_shock_ar,
        demand_shock_sd=config.demand_shock_sd,
        price_endogeneity=config.price_endogeneity,
        day_of_week=list(defaults.DAY_OF_WEEK),
        competitor_personalities={c.name: c.personality for c in config.competitors},
        extra=extra,
        notes=notes,
    )


def _notes(
    config: SimulationConfig,
    catalogue: Catalogue,
    own_sales: pd.DataFrame,
    comps: CompetitorPrices | None,
) -> list[str]:
    discounted = (own_sales["price"] < own_sales["original_price"]).mean()
    stockouts = own_sales["stockout"].mean()
    shops = count(len(config.competitors), "competitor") if comps else "no competitors"
    return [
        f"Simulated market: {count(catalogue.n_products, 'product')} in "
        f"{count(len(catalogue.categories), 'category')}, {shops}, "
        f"{count(config.n_days, 'day')} from {day(config.start_date)} (seed {config.seed}), "
        "with prices and costs in Georgian lari (GEL).",
        f"Discounted on {percent(discounted)} of product-days; sold out on "
        f"{percent(stockouts, 1)}.",
        "The true parameters are known, so the Validation page can check every estimate.",
    ]
