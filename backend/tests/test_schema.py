"""Validation rules of the shared models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pricelab.schema import CategoryConfig, Interval, SimulationConfig


def test_default_simulation_config_is_valid() -> None:
    config = SimulationConfig()
    assert len(config.categories) == 6
    assert len(config.competitors) == 4
    assert all(c.elasticity < -1 for c in config.categories)


def test_elasticity_must_be_below_minus_one() -> None:
    with pytest.raises(ValidationError, match="elasticity"):
        CategoryConfig(name="x", elasticity=-0.8, cross_elasticity=0.5, price_low=1, price_high=2)


def test_price_range_must_be_increasing() -> None:
    with pytest.raises(ValidationError, match="price_high"):
        CategoryConfig(name="x", elasticity=-2, cross_elasticity=0.5, price_low=5, price_high=2)


def test_duplicate_category_names_are_rejected() -> None:
    cat = CategoryConfig(name="TVs", elasticity=-2, cross_elasticity=0.5, price_low=1, price_high=2)
    with pytest.raises(ValidationError, match="unique"):
        SimulationConfig(categories=[cat, cat])


def test_unknown_fields_and_nan_are_rejected() -> None:
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate({"n_dayz": 100})
    with pytest.raises(ValidationError):
        Interval(mean=float("nan"), lo=0, hi=1)
