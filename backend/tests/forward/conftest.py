"""Simulated markets and fitted ladders shared by the forward-model tests (fitted once)."""

from __future__ import annotations

import pytest

from pricelab.models.forward import DriversFit, fit_drivers
from pricelab.schema import Dataset, DriversConfig, SimulationConfig
from pricelab.sim import simulate_market


def market(**settings: object) -> Dataset:
    config = SimulationConfig(**{"n_products": 120, "n_days": 365, **settings})
    return simulate_market(config, dataset_id="fwd")


@pytest.fixture(scope="session")
def censoring_market() -> Dataset:
    return market(stockout_level="high", price_endogeneity=0.0, seed=101)


@pytest.fixture(scope="session")
def censoring_fit(censoring_market: Dataset) -> DriversFit:
    return fit_drivers(censoring_market, DriversConfig())


@pytest.fixture(scope="session")
def endogeneity_market() -> Dataset:
    return market(stockout_level="none", price_endogeneity=1.0, seed=102)


@pytest.fixture(scope="session")
def endogeneity_fit(endogeneity_market: Dataset) -> DriversFit:
    return fit_drivers(endogeneity_market, DriversConfig())


@pytest.fixture(scope="session")
def default_market() -> Dataset:
    return market(n_products=60, seed=103)


@pytest.fixture(scope="session")
def default_fit(default_market: Dataset) -> DriversFit:
    return fit_drivers(default_market, DriversConfig())
