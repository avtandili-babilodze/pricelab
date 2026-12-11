"""What-if scenarios and best-price recommendations (computed on request)."""

from __future__ import annotations

from fastapi import APIRouter

from pricelab.api.common import errors
from pricelab.api.deps import Services
from pricelab.schema import (
    BestPriceRequest,
    BestPriceResult,
    BestPriceTable,
    BestPriceTableRequest,
    WhatIfRequest,
    WhatIfResult,
)

router = APIRouter(prefix="/datasets/{dataset_id}", tags=["scenarios"])


@router.post(
    "/what-if",
    operation_id="run_what_if",
    response_model=WhatIfResult,
    summary="Predict a scenario against the no-change baseline, with intervals",
    responses=errors(404, 409, 422),
)
def run_what_if(dataset_id: str, request: WhatIfRequest, services: Services) -> WhatIfResult:
    return services.what_if(dataset_id, request)


@router.post(
    "/best-price",
    operation_id="run_best_price",
    response_model=BestPriceResult,
    summary="The profit-maximising price for one product, with its range and profit curve",
    responses=errors(404, 409, 422),
)
def run_best_price(
    dataset_id: str, request: BestPriceRequest, services: Services
) -> BestPriceResult:
    return services.best_price(dataset_id, request)


@router.post(
    "/best-price/table",
    operation_id="run_best_price_table",
    response_model=BestPriceTable,
    summary="Best-price recommendations for every product of a category",
    responses=errors(404, 409, 422),
)
def run_best_price_table(
    dataset_id: str, request: BestPriceTableRequest, services: Services
) -> BestPriceTable:
    return services.best_price_table(dataset_id, request)
