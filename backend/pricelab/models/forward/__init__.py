"""Forward demand models M0-M4 (PLAN 7.1). Owner: track 1 (science)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pricelab.progress import ProgressFn, noop_progress
from pricelab.schema import Dataset, DriversConfig, DriversResult, ModelId


@dataclass
class DriversFit:
    """The output of `fit_drivers`: the API result plus the fitted model objects.

    `models` maps each successfully fitted model id to a picklable fitted-model object that the
    what-if engine and the optimiser use to predict demand for new scenarios and to draw
    parameters for the parametric bootstrap. Its interface is documented where it is defined.
    """

    result: DriversResult
    models: dict[ModelId, Any] = field(default_factory=dict)


def fit_drivers(
    dataset: Dataset, config: DriversConfig, *, progress: ProgressFn = noop_progress
) -> DriversFit:
    """Fit the requested models of the M0-M4 ladder on a dataset."""
    raise NotImplementedError("track 1: forward models")
