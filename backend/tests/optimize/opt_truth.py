"""The true expected demand of a simulated market, to check the optimiser against the truth.

The simulator (`pricelab.sim.market`) draws demand for product i (category c) on day t from

    log λ_it = log d_i + s_dow(t) + s_c(t) + Σ_e h_e E_e(t)
               + ε_c log(p / p̄_i) + κ_c log(q / p̄_i) + ρ · share_oos + u_it,

with a stationary AR(1) shock u_it ~ N(0, σ² / (1 − φ²)). A fitted model predicts demand when
the shock is not known, so the matching target is the *average* over the shock:

    E_u[λ] = exp(log λ − u) · E[exp(u)],   E[exp(u)] = exp(σ² / (2 (1 − φ²)))   (lognormal mean).

Everything in that formula is recorded in `dataset.truth` except the base demand d_i and the
typical list price p̄_i, which are drawn with the catalogue. They are recovered by re-drawing
the catalogue from the simulator's own random stream (the first of seven spawned from the
seed); `simulated_catalogue` checks the result against the products table, so a change in the
simulator's stream layout fails loudly here instead of producing a wrong truth.
"""

from __future__ import annotations

import dataclasses
from datetime import timedelta

import numpy as np
import pandas as pd

from pricelab.features.calendar import (
    DAYS_PER_YEAR,
    EventCalendar,
    day_numbers,
    event_exposure,
    listed_matrix,
    weekday,
)
from pricelab.optimize.context import Scenario, resolve_window, scenario_table
from pricelab.retail_calendar import build_calendar
from pricelab.schema import Dataset, ResolvedScenario
from pricelab.sim.catalogue import Catalogue, build_catalogue

CATALOGUE_STREAM = 0
"""Index of the catalogue's random stream among the simulator's spawned streams."""
N_STREAMS = 7


def simulated_catalogue(dataset: Dataset) -> Catalogue:
    """The simulator's catalogue of `dataset` (base demand and list prices included)."""
    assert dataset.truth is not None, "not a simulated dataset"
    config = dataset.truth.config
    streams = np.random.SeedSequence(config.seed).spawn(N_STREAMS)
    catalogue = build_catalogue(config, np.random.default_rng(streams[CATALOGUE_STREAM]))
    products = dataset.products.sort_values("product_id")
    same = np.array_equal(catalogue.product_ids, products["product_id"].astype("str")) and (
        np.allclose(catalogue.base_cost, products["unit_cost"].to_numpy(dtype=float))
    )
    assert same, "re-drawn catalogue differs from the dataset: did the simulator's streams change?"
    return catalogue


def shock_mean_factor(dataset: Dataset) -> float:
    """E[exp(u)] of the stationary AR(1) demand shock: exp(σ² / (2 (1 − φ²)))."""
    truth = dataset.truth
    assert truth is not None
    return float(np.exp(truth.demand_shock_sd**2 / (2.0 * (1.0 - truth.demand_shock_ar**2))))


def true_expected_demand(dataset: Dataset, scenario: pd.DataFrame) -> np.ndarray:
    """E_u[λ] for every row of a scenario table (`models.demand.SCENARIO_COLUMNS`).

    The event days come from the table's `events` column and the build-up ramps from the
    built-in calendar, as in the simulator. Only the events the simulator used (those in
    `truth.event_lifts`) have an effect.
    """
    truth = dataset.truth
    assert truth is not None
    catalogue = simulated_catalogue(dataset)
    index = pd.Index(catalogue.product_ids).get_indexer(scenario["product_id"].astype("str"))
    assert (index >= 0).all(), "scenario has products the simulator never made"
    names = [c.name for c in truth.config.categories]
    category = catalogue.category_index[index]

    def per_category(values: dict[str, float]) -> np.ndarray:
        return np.array([values.get(name, 0.0) for name in names])[category]

    days = day_numbers(scenario["date"])
    last = pd.Timestamp(scenario["date"].max()).date()
    calendar = EventCalendar.from_table(
        build_calendar(truth.config.start_date, last + timedelta(days=60))
    )
    keys = list(truth.event_lifts)
    exposure = event_exposure(days, calendar, keys, listed=listed_matrix(scenario["events"], keys))
    lifts = np.array([truth.event_lifts[k] for k in keys])
    season = {
        wave: per_category({c: truth.extra[f"season:{c}:{wave}"] for c in names})
        for wave in ("sin1", "cos1")
    }
    angle = 2.0 * np.pi * days / DAYS_PER_YEAR
    ref = catalogue.list_price[index]
    log_mean = (
        np.log(catalogue.base_demand[index])
        + np.asarray(truth.day_of_week)[weekday(days)]
        + np.sin(angle) * season["sin1"]
        + np.cos(angle) * season["cos1"]
        + exposure @ lifts
        + per_category(truth.elasticity) * np.log(scenario["price"].to_numpy(dtype=float) / ref)
    )
    if truth.cross_elasticity:
        q = scenario["competitor_price"].to_numpy(dtype=float)
        share = scenario["competitor_out_of_stock_share"].to_numpy(dtype=float)
        log_mean += per_category(truth.cross_elasticity) * np.log(q / ref)
        log_mean += truth.competitor_stockout_effect * share
    return np.exp(log_mean) * shock_mean_factor(dataset)


def true_window_demand(dataset: Dataset, inputs: ResolvedScenario) -> float:
    """True expected demand over a what-if window with the calendar's events (the baseline)."""
    window, _ = resolve_window(dataset, inputs.start_date, inputs.days)
    scenario = Scenario(
        product_id=inputs.product_id,
        price=inputs.price,
        original_price=inputs.original_price,
        competitor_price=inputs.competitor_price,
        competitor_out_of_stock_share=inputs.competitor_out_of_stock_share,
        stock_on_hand=inputs.stock_on_hand,
        unit_cost=inputs.unit_cost,
        period_events=window.calendar_events,
    )
    return float(true_expected_demand(dataset, scenario_table(window, [scenario])).sum())


def true_optimum(cost: float, elasticity: float) -> float:
    """c · ε / (1 + ε): the profit-maximising price of the true constant-elasticity demand."""
    assert elasticity < -1.0
    return cost * elasticity / (1.0 + elasticity)


def without_stock(dataset: Dataset) -> Dataset:
    """The dataset with its stock columns removed: no stock cap on the scenario or the baseline.

    A model fitted on the full data still predicts it (its low-stock term is 0 for an unknown
    stock), so price effects can be read off without the cap bending them.
    """
    sales = dataset.own_sales.drop(columns=["stock_on_hand", "stockout"], errors="ignore")
    return dataclasses.replace(dataset, own_sales=sales)
