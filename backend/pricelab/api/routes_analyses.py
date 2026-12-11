"""Analyses that run as background jobs: drivers, accuracy, competitor forecast, validation.

Each analysis has the same two endpoints:

- `POST /datasets/{id}/analyses/<kind>` starts a job and returns its `JobStatus` (202);
- `GET  /datasets/{id}/analyses/<kind>` returns the latest result, or 409
  `analysis_not_ready` if it has never run successfully.
"""

from __future__ import annotations

from typing import cast

from fastapi import APIRouter, status

from pricelab.api.common import errors
from pricelab.api.deps import Services
from pricelab.schema import (
    AccuracyConfig,
    AccuracyResult,
    CompetitorForecastConfig,
    CompetitorForecastResult,
    DriversConfig,
    DriversResult,
    JobStatus,
    ValidationConfig,
    ValidationResult,
)

router = APIRouter(prefix="/datasets/{dataset_id}/analyses", tags=["analyses"])

_STARTED = status.HTTP_202_ACCEPTED


@router.post(
    "/drivers",
    operation_id="run_drivers",
    response_model=JobStatus,
    status_code=_STARTED,
    summary="Fit the forward models M0-M4",
    responses=errors(404, 422),
)
def run_drivers(dataset_id: str, config: DriversConfig, services: Services) -> JobStatus:
    return services.start_analysis(dataset_id, "drivers", config)


@router.get(
    "/drivers",
    operation_id="get_drivers",
    response_model=DriversResult,
    summary="Latest drivers result: every model's estimates with 95% intervals",
    responses=errors(404, 409),
)
def get_drivers(dataset_id: str, services: Services) -> DriversResult:
    return cast(DriversResult, services.get_result(dataset_id, "drivers"))


@router.post(
    "/accuracy",
    operation_id="run_accuracy",
    response_model=JobStatus,
    status_code=_STARTED,
    summary="Run the time-split backtest",
    responses=errors(404, 422),
)
def run_accuracy(dataset_id: str, config: AccuracyConfig, services: Services) -> JobStatus:
    return services.start_analysis(dataset_id, "accuracy", config)


@router.get(
    "/accuracy",
    operation_id="get_accuracy",
    response_model=AccuracyResult,
    summary="Latest backtest: metrics, predicted vs. actual, feature importance",
    responses=errors(404, 409),
)
def get_accuracy(dataset_id: str, services: Services) -> AccuracyResult:
    return cast(AccuracyResult, services.get_result(dataset_id, "accuracy"))


@router.post(
    "/competitor-forecast",
    operation_id="run_competitor_forecast",
    response_model=JobStatus,
    status_code=_STARTED,
    summary="Fit the reverse model and forecast competitor discounts",
    responses=errors(404, 422),
)
def run_competitor_forecast(
    dataset_id: str, config: CompetitorForecastConfig, services: Services
) -> JobStatus:
    return services.start_analysis(dataset_id, "competitor_forecast", config)


@router.get(
    "/competitor-forecast",
    operation_id="get_competitor_forecast",
    response_model=CompetitorForecastResult,
    summary="Latest competitor-discount forecast with backtest metrics",
    responses=errors(404, 409),
)
def get_competitor_forecast(dataset_id: str, services: Services) -> CompetitorForecastResult:
    return cast(CompetitorForecastResult, services.get_result(dataset_id, "competitor_forecast"))


@router.post(
    "/validation",
    operation_id="run_validation",
    response_model=JobStatus,
    status_code=_STARTED,
    summary="Compare with the truth and run the Monte Carlo study (simulated data only)",
    responses=errors(404, 409, 422),
)
def run_validation(dataset_id: str, config: ValidationConfig, services: Services) -> JobStatus:
    return services.start_analysis(dataset_id, "validation", config)


@router.get(
    "/validation",
    operation_id="get_validation",
    response_model=ValidationResult,
    summary="Latest validation: truth vs. estimate, Monte Carlo bias and coverage",
    responses=errors(404, 409),
)
def get_validation(dataset_id: str, services: Services) -> ValidationResult:
    return cast(ValidationResult, services.get_result(dataset_id, "validation"))
