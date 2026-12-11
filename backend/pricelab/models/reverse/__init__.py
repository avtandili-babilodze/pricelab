"""Reverse model: what drives competitor prices, and when they will discount (PLAN 7.2).

Owner: track 5.
"""

from __future__ import annotations

from pricelab.progress import ProgressFn, noop_progress
from pricelab.schema import CompetitorForecastConfig, CompetitorForecastResult, Dataset


def run_competitor_forecast(
    dataset: Dataset, config: CompetitorForecastConfig, *, progress: ProgressFn = noop_progress
) -> CompetitorForecastResult:
    """Explanatory regression, discount-probability forecast and its backtest.

    Without competitor data, return a result with `available=False` and a reason.
    """
    raise NotImplementedError("track 5")
