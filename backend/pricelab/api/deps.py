"""FastAPI dependencies: access to the per-process `AppServices`."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from pricelab.services import AppServices


def get_services(request: Request) -> AppServices:
    services: AppServices = request.app.state.services
    return services


Services = Annotated[AppServices, Depends(get_services)]
