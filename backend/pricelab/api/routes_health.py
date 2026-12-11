"""Health check: the frontend's first call, and the 'backend OK' badge."""

from __future__ import annotations

from fastapi import APIRouter

from pricelab import __version__
from pricelab.api.deps import Services
from pricelab.schema import Health

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    operation_id="get_health",
    response_model=Health,
    summary="Backend status and whether AI explanations are available",
)
def get_health(services: Services) -> Health:
    return Health(status="ok", version=__version__, ai_available=services.ai_available())
