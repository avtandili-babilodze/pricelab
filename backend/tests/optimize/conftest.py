"""Fixtures for the what-if and best-price tests: a synthetic dataset and a stand-in model."""

from __future__ import annotations

import pytest

from pricelab.models.forward import DriversFit
from pricelab.schema import Dataset
from tests.optimize.opt_stand_in import StandInModel, make_dataset, make_fit, model_for


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return make_dataset()


@pytest.fixture(scope="session")
def model(dataset: Dataset) -> StandInModel:
    return model_for(dataset)


@pytest.fixture(scope="session")
def fit(model: StandInModel) -> DriversFit:
    return make_fit(model)
