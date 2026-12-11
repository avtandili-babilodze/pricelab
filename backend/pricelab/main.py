"""The FastAPI application: the `/api` routes plus the built frontend served at `/`."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pricelab import __version__
from pricelab.api import api_router
from pricelab.errors import NotFound, PriceLabError
from pricelab.services import AppServices
from pricelab.settings import Settings, get_settings

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, services: AppServices | None = None) -> FastAPI:
    """Build the app. `services` (or a fresh `AppServices`) is attached when the app starts.

    Creating the app has no side effects (nothing is written to disk until it starts), so
    scripts can import it, for example to export the OpenAPI document.
    """
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or AppServices(settings)
        try:
            yield
        finally:
            app.state.services.shutdown()

    app = FastAPI(
        title="PriceLab API",
        version=__version__,
        description="Competitor-aware pricing analytics. All endpoints live under /api.",
        lifespan=lifespan,
    )
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    app.include_router(api_router)
    _add_error_handlers(app)
    _serve_frontend(app, settings)
    return app


def _add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(PriceLabError)
    async def pricelab_error(_: Request, exc: PriceLabError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status, content={"detail": exc.message, "code": exc.code}
        )

    @app.exception_handler(RequestValidationError)
    async def request_invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'] if p != 'body')}: {err['msg']}"
            for err in exc.errors()
        )
        return JSONResponse(
            status_code=422,
            content={"detail": problems or "Invalid request.", "code": "invalid_input"},
        )


def _serve_frontend(app: FastAPI, settings: Settings) -> None:
    """Serve `frontend/dist` (if built) with a fallback to index.html for client-side routes."""
    dist = settings.frontend_dist
    index = dist / "index.html"
    if not index.is_file():
        log.warning("frontend/dist is missing: run `npm run build` in frontend/ to serve the UI")
        return
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise NotFound(f"No API route /{path}.")
        candidate = (dist / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(dist.resolve()):
            return FileResponse(candidate)
        return FileResponse(index)
