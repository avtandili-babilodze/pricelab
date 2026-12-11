"""Validation against the simulator's truth and the Monte Carlo study (PLAN 7.6). Owner: track 1."""

from __future__ import annotations

from pricelab.progress import ProgressFn, noop_progress
from pricelab.schema import Dataset, DriversResult, ValidationConfig, ValidationResult


def run_validation(
    dataset: Dataset,
    config: ValidationConfig,
    *,
    drivers: DriversResult | None = None,
    progress: ProgressFn = noop_progress,
) -> ValidationResult:
    """Compare estimates with the truth on this dataset, then run the Monte Carlo study.

    `dataset` must be simulated (raise `pricelab.errors.NotSimulated` otherwise). The Monte Carlo
    markets reuse its simulation config, resized to `config.n_products` x `config.n_days`, with
    each scenario's overrides applied. `drivers`, when given, is reused for the single-run
    comparison instead of refitting.
    """
    raise NotImplementedError("track 1: validation")
