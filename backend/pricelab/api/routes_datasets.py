"""Datasets: simulate, list, inspect and delete; overview, products and series."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from pricelab.api.common import errors
from pricelab.api.deps import Services
from pricelab.schema import (
    DatasetOverview,
    DatasetSummary,
    JobStatus,
    ProductInfo,
    ProductSeries,
    SimulationConfig,
    SimulationTruth,
)

router = APIRouter(tags=["datasets"])


@router.get(
    "/simulation/defaults",
    operation_id="get_simulation_defaults",
    response_model=SimulationConfig,
    summary="Default simulator settings, to prefill the form",
)
def get_simulation_defaults() -> SimulationConfig:
    return SimulationConfig()


@router.post(
    "/datasets/simulate",
    operation_id="simulate_dataset",
    response_model=JobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a job that simulates a market and saves it as a new dataset",
    responses=errors(422),
)
def simulate_dataset(config: SimulationConfig, services: Services) -> JobStatus:
    return services.start_simulation(config)


@router.get(
    "/datasets",
    operation_id="list_datasets",
    response_model=list[DatasetSummary],
    summary="All datasets, newest first",
)
def list_datasets(services: Services) -> list[DatasetSummary]:
    return services.list_datasets()


@router.get(
    "/datasets/{dataset_id}",
    operation_id="get_dataset",
    response_model=DatasetSummary,
    summary="One dataset's summary, including the state of its analyses",
    responses=errors(404),
)
def get_dataset(dataset_id: str, services: Services) -> DatasetSummary:
    return services.dataset_summary(dataset_id)


@router.delete(
    "/datasets/{dataset_id}",
    operation_id="delete_dataset",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a dataset and all its results",
    responses=errors(404),
)
def delete_dataset(dataset_id: str, services: Services) -> Response:
    services.delete_dataset(dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/datasets/{dataset_id}/overview",
    operation_id="get_overview",
    response_model=DatasetOverview,
    summary="KPIs, per-category statistics, data quality and events",
    responses=errors(404),
)
def get_overview(dataset_id: str, services: Services) -> DatasetOverview:
    return services.overview(dataset_id)


@router.get(
    "/datasets/{dataset_id}/products",
    operation_id="list_products",
    response_model=list[ProductInfo],
    summary="All products with headline statistics",
    responses=errors(404),
)
def list_products(dataset_id: str, services: Services) -> list[ProductInfo]:
    return services.products(dataset_id)


@router.get(
    "/datasets/{dataset_id}/products/{product_id}/series",
    operation_id="get_product_series",
    response_model=ProductSeries,
    summary="One product over time: our and competitors' prices, sales, stock and events",
    responses=errors(404),
)
def get_product_series(dataset_id: str, product_id: str, services: Services) -> ProductSeries:
    return services.product_series(dataset_id, product_id)


@router.get(
    "/datasets/{dataset_id}/truth",
    operation_id="get_truth",
    response_model=SimulationTruth,
    summary="The true parameters of a simulated dataset",
    responses=errors(404, 409),
)
def get_truth(dataset_id: str, services: Services) -> SimulationTruth:
    return services.truth(dataset_id)
