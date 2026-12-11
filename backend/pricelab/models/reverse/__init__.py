"""Reverse model: what drives competitor prices, and when they will discount (PLAN 7.2).

Owner: track 5.

Modules: `panel` (daily prices to weekly panels), `events` (retail-event calendar features),
`drivers` (fixed-effects regression of discount depth with two-way clustered errors),
`features` (leakage-free forecast rows), `classifiers` (base rate, last year, logistic,
LightGBM, depth model), `metrics` (AUC, Brier, log loss, calibration) and `forecast` (the
orchestration).
"""

from __future__ import annotations

from pricelab.models.reverse import forecast as _forecast
from pricelab.progress import ProgressFn, noop_progress
from pricelab.schema import CompetitorForecastConfig, CompetitorForecastResult, Dataset

__all__ = ["run_competitor_forecast"]


def run_competitor_forecast(
    dataset: Dataset, config: CompetitorForecastConfig, *, progress: ProgressFn = noop_progress
) -> CompetitorForecastResult:
    """Explanatory regression, discount-probability forecast and its backtest.

    Without competitor data, return a result with `available=False` and a reason. Raises
    `InvalidInput` when the competitor history is too short for the requested backtest.
    """
    return _forecast.run(dataset, config, progress=progress)
