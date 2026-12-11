"""Errors that service code raises and the API turns into JSON error responses.

Every error response has the shape `{"detail": "<human message>", "code": "<machine code>"}`
(see `schema.common.ErrorResponse`). Service packages raise these instead of FastAPI's
`HTTPException`, so they stay independent of the web layer.
"""

from __future__ import annotations

from typing import Literal

ErrorCode = Literal[
    "not_found",
    "analysis_not_ready",
    "not_simulated",
    "invalid_input",
    "validation_failed",
    "conflict",
    "ai_unavailable",
    "ai_cap_reached",
    "ai_failed",
    "internal",
]


class PriceLabError(Exception):
    """Base class. `status` is the HTTP status the API returns."""

    status: int = 500
    code: ErrorCode = "internal"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFound(PriceLabError):
    status, code = 404, "not_found"


class AnalysisNotReady(PriceLabError):
    """A result was requested before the analysis that produces it has run."""

    status, code = 409, "analysis_not_ready"


class NotSimulated(PriceLabError):
    """A feature that needs the simulator's ground truth was used on real data."""

    status, code = 409, "not_simulated"


class InvalidInput(PriceLabError):
    status, code = 422, "invalid_input"


class ValidationFailed(PriceLabError):
    """Uploaded data has errors that block the import (the report lists them)."""

    status, code = 422, "validation_failed"


class Conflict(PriceLabError):
    status, code = 409, "conflict"


class AiUnavailable(PriceLabError):
    """No Claude API credentials, or the SDK is not installed."""

    status, code = 503, "ai_unavailable"


class AiCapReached(PriceLabError):
    """The session spending cap for AI explanations would be exceeded."""

    status, code = 402, "ai_cap_reached"


class AiFailed(PriceLabError):
    """The Claude API call failed (network, rate limit, refusal)."""

    status, code = 502, "ai_failed"
