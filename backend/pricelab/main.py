"""The FastAPI application: the `/api` routes plus the built frontend served at `/`."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pricelab import __version__
from pricelab.api import api_router
from pricelab.errors import NotFound, PriceLabError
from pricelab.settings import get_settings

log = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title="PriceLab API",
        version=__version__,
        description="Competitor-aware pricing analytics. All endpoints live under /api.",
    )
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    app.include_router(api_router)
    _add_error_handlers(app)
    _serve_frontend(app)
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


def _serve_frontend(app: FastAPI) -> None:
    """Serve `frontend/dist` (if built) with a fallback to index.html for client-side routes."""
    dist = get_settings().frontend_dist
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


app = create_app()
