"""`ResultBundle`: every stored result of one dataset. Export and Explain both work from it."""

from __future__ import annotations

from dataclasses import dataclass, field

from pricelab.schema.analyses import (
    AccuracyResult,
    CompetitorForecastResult,
    DriversResult,
    ValidationResult,
)
from pricelab.schema.datasets import DatasetSummary
from pricelab.schema.scenarios import BestPriceResult, BestPriceTable, WhatIfResult


@dataclass
class ResultBundle:
    """The latest result of each analysis for one dataset (`None` = not run yet).

    `best_price` and `best_price_table` are the most recent on-demand computations, and
    `what_ifs` the most recent what-if scenarios (newest first), so that Export and Explain can
    describe what the user last looked at.
    """

    summary: DatasetSummary
    drivers: DriversResult | None = None
    accuracy: AccuracyResult | None = None
    competitor_forecast: CompetitorForecastResult | None = None
    validation: ValidationResult | None = None
    best_price: BestPriceResult | None = None
    best_price_table: BestPriceTable | None = None
    what_ifs: list[WhatIfResult] = field(default_factory=list)
