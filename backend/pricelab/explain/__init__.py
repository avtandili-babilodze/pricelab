"""Plain-language explanations of results with the Claude API (PLAN section 9). Owner: track 4.

Optional feature: without credentials `Explainer.status()` reports `available=False` with a
reason, and the rest of the app is unaffected.
"""

from __future__ import annotations

from pricelab.schema import (
    ExplainEstimate,
    ExplainRequest,
    ExplainResponse,
    ExplainSettings,
    ExplainStatus,
    ResultBundle,
)


class Explainer:
    """One instance per server process; it holds the cache and the session spend."""

    def __init__(self, *, model: str, session_cap_usd: float) -> None:
        raise NotImplementedError("track 4")

    def status(self) -> ExplainStatus:
        raise NotImplementedError("track 4")

    def update_settings(self, settings: ExplainSettings) -> ExplainStatus:
        raise NotImplementedError("track 4")

    def estimate(self, request: ExplainRequest, bundle: ResultBundle) -> ExplainEstimate:
        """Cost estimate for explaining the page's latest result (no API call)."""
        raise NotImplementedError("track 4")

    def explain(self, request: ExplainRequest, bundle: ResultBundle) -> ExplainResponse:
        """Explain the page's latest result.

        Raises `AnalysisNotReady` when the page has no result yet, `AiUnavailable` without
        credentials, `AiCapReached` when the call would exceed the session cap, and `AiFailed`
        when the API call fails.
        """
        raise NotImplementedError("track 4")
