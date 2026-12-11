"""Accuracy test: time-split backtest of seasonal-naive vs. GLM vs. LightGBM (PLAN 7.3).

Owner: track 5.
"""

from __future__ import annotations

from pricelab.progress import ProgressFn, noop_progress
from pricelab.schema import AccuracyConfig, AccuracyResult, Dataset


def run_accuracy(
    dataset: Dataset, config: AccuracyConfig, *, progress: ProgressFn = noop_progress
) -> AccuracyResult:
    raise NotImplementedError("track 5")
