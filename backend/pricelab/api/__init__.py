"""HTTP API. Every route lives under `/api`; see docs/API.md for the full contract."""

from __future__ import annotations

from fastapi import APIRouter

from pricelab.api import (
    routes_analyses,
    routes_datasets,
    routes_explain,
    routes_health,
    routes_imports,
    routes_jobs,
    routes_scenarios,
)

api_router = APIRouter(prefix="/api")
for _module in (
    routes_health,
    routes_datasets,
    routes_analyses,
    routes_scenarios,
    routes_jobs,
    routes_imports,
    routes_explain,
):
    api_router.include_router(_module.router)

__all__ = ["api_router"]
