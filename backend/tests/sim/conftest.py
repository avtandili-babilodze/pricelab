"""Simulated markets shared by the simulator tests (simulated once per session)."""

from __future__ import annotations

import pytest

from pricelab.schema import Dataset
from tests.sim.sim_helpers import simulate


@pytest.fixture(scope="session")
def market() -> Dataset:
    """Default behaviour, 40 products over 400 days."""
    return simulate()


@pytest.fixture(scope="session")
def exogenous_market() -> Dataset:
    return simulate(price_endogeneity=0.0, seed=11)


@pytest.fixture(scope="session")
def endogenous_market() -> Dataset:
    return simulate(price_endogeneity=2.0, seed=11)
