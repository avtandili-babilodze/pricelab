"""Helpers shared by the routers."""

from __future__ import annotations

from typing import Any

from pricelab.schema import ErrorResponse

_ERROR_TEXT = {
    402: "AI session spending cap reached",
    404: "Not found",
    409: "Conflict: the result needs another analysis first, or the data cannot support it",
    422: "Invalid input or data that failed validation",
    502: "The Claude API call failed",
    503: "AI explanations are unavailable (no credentials)",
}


def errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI `responses` entries for error statuses, all with the `ErrorResponse` body."""
    return {
        status: {"model": ErrorResponse, "description": _ERROR_TEXT[status]} for status in statuses
    }
