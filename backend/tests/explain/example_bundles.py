"""Result bundles built from `contract/examples/` (illustrative numbers in the real shapes).

Shared by the explain and export tests.
"""

from __future__ import annotations

import json
from typing import Any

from pricelab.api.examples import example_path
from pricelab.schema import (
    AccuracyResult,
    BestPriceResult,
    BestPriceTable,
    CompetitorForecastResult,
    DatasetSummary,
    DriversResult,
    ResultBundle,
    ValidationResult,
    WhatIfResult,
)


def example_json(operation_id: str) -> Any:
    return json.loads(example_path(operation_id).read_text("utf-8"))


def dataset_summary(*, source: str = "simulated") -> DatasetSummary:
    data = example_json("get_dataset")
    data["source"] = source
    data["capabilities"]["has_truth"] = source == "simulated"
    if source != "simulated":
        data["notices"] = []
    return DatasetSummary.model_validate(data)


def drivers_result(*, simulated: bool = True) -> DriversResult:
    data = example_json("get_drivers")
    if not simulated:  # real data has no true values
        data["is_simulated"] = False
        data["notices"] = []
        for model in data["models"]:
            for estimate in model["estimates"]:
                estimate["true_value"] = None
    return DriversResult.model_validate(data)


def full_bundle(*, source: str = "simulated") -> ResultBundle:
    """Every result present, as after running every analysis and scenario."""
    return ResultBundle(
        summary=dataset_summary(source=source),
        drivers=drivers_result(simulated=source == "simulated"),
        accuracy=AccuracyResult.model_validate(example_json("get_accuracy")),
        competitor_forecast=CompetitorForecastResult.model_validate(
            example_json("get_competitor_forecast")
        ),
        validation=ValidationResult.model_validate(example_json("get_validation")),
        best_price=BestPriceResult.model_validate(example_json("run_best_price")),
        best_price_table=BestPriceTable.model_validate(example_json("run_best_price_table")),
        what_ifs=[WhatIfResult.model_validate(example_json("run_what_if"))],
    )


def empty_bundle(*, source: str = "simulated") -> ResultBundle:
    """A fresh dataset: nothing has been run yet."""
    return ResultBundle(summary=dataset_summary(source=source))
