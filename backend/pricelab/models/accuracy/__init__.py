"""Accuracy test: time-split backtest of seasonal-naive vs. GLM vs. LightGBM (PLAN 7.3).

Owner: track 5.

Modules: `splits` (time folds), `naive` (seasonal-naive baseline), `glm` (fit through the
forward models, predictive distribution of sales), `gbm` (LightGBM with conformal intervals),
`predictive` (negative-binomial sales under a stock cap), `metrics` (WAPE, RMSE, MAE, bias,
coverage) and `backtest` (the orchestration). `run_backtest` is the same function with the GLM
fitting step and a few settings exposed, for tests and for the Monte Carlo study.
"""

from __future__ import annotations

from pricelab.models.accuracy.backtest import BacktestOptions, run_backtest
from pricelab.models.accuracy.glm import GlmFitter, fit_glm_with_drivers
from pricelab.progress import ProgressFn, noop_progress
from pricelab.schema import AccuracyConfig, AccuracyResult, Dataset

__all__ = [
    "BacktestOptions",
    "GlmFitter",
    "fit_glm_with_drivers",
    "run_accuracy",
    "run_backtest",
]


def run_accuracy(
    dataset: Dataset, config: AccuracyConfig, *, progress: ProgressFn = noop_progress
) -> AccuracyResult:
    """Backtest seasonal naive, the GLM (`config.glm_model`, fitted by the forward models) and
    LightGBM on the last `config.holdout_weeks` (times `config.rolling_origins`) of the data.

    Raises `InvalidInput` when the data are too short or the GLM cannot be fitted.
    """
    return run_backtest(dataset, config, progress=progress)
