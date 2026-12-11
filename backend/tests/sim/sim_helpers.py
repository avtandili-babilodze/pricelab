"""Helpers for the simulator tests: small markets and the demand-shock reconstruction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricelab.features import build_design, learn_feature_spec
from pricelab.features.calendar import WEEKDAY_NAMES
from pricelab.models.demand import scenario_from_history
from pricelab.schema import Dataset, SimulationConfig, SimulationTruth
from pricelab.sim import simulate_market


def simulate(**settings: object) -> Dataset:
    config = SimulationConfig(**{"n_products": 40, "n_days": 400, "seed": 3, **settings})
    return simulate_market(config, dataset_id="test")


def true_coefficient(term: str, truth: SimulationTruth) -> float:
    """The simulator's true coefficient of a design-matrix column (0 for absent terms)."""
    kind, _, rest = term.partition(":")
    if kind == "elasticity":
        return truth.elasticity[rest]
    if kind == "cross":
        return truth.cross_elasticity[rest]
    if kind == "event":
        return truth.event_lifts[rest]
    if kind == "dow":
        return truth.day_of_week[WEEKDAY_NAMES.index(rest)] - truth.day_of_week[0]
    if term == "rho":
        return truth.competitor_stockout_effect
    return truth.extra.get(term, 0.0)


def demand_shock(dataset: Dataset) -> pd.DataFrame:
    """Recover the demand shock from the published tables and the truth.

    log λ_it minus every known term, with the product means removed, leaves u_it - ū_i
    exactly if (and only if) the shared feature definitions reproduce the simulator's demand
    equation. Returns columns product_id, date, shock, log_price_within, log_cost_within.
    """
    history = scenario_from_history(dataset)
    spec, _ = learn_feature_spec(history, dataset.products, dataset.calendar, "daily")
    design = build_design(history, spec)
    beta = np.array([true_coefficient(t, dataset.truth) for t in design.names])
    true_demand = dataset.true_demand.set_index(["date", "product_id"])["expected_demand"]
    expected = true_demand.reindex(pd.MultiIndex.from_frame(history[["date", "product_id"]]))
    frame = pd.DataFrame(
        {
            "product_id": history["product_id"],
            "date": history["date"],
            "shock": np.log(expected.to_numpy()) - design.X @ beta,
            "log_price": np.log(history["price"]),
            "log_cost": np.log(history["cost"]),
        }
    )
    within = frame.groupby("product_id")[["shock", "log_price", "log_cost"]].transform(
        lambda col: col - col.mean()
    )
    frame[["shock", "log_price_within", "log_cost_within"]] = within.to_numpy()
    return frame.sort_values(["product_id", "date"], ignore_index=True)
