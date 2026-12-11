"""Plain-language explanations of results with the Claude API (PLAN section 9). Owner: track 4.

Optional feature: without credentials `Explainer.status()` reports `available=False` with a
reason, and the rest of the app is unaffected.

Internals:
- `summaries`: the numbers-only JSON summary of one page's result (what the AI may see);
- `prompt`: the fixed system prompt (rules and glossary) and the per-request message;
- `pricing`: model prices from the `claude-api` skill and the cost arithmetic;
- `cache`: finished explanations in memory and on disk, keyed by a hash of the inputs;
- `claude`: the SDK call, the credentials check and the error mapping;
- `service`: availability, estimate, session cap and the explain flow.
"""

from __future__ import annotations

from pricelab.explain.service import ExplainService
from pricelab.settings import get_settings

__all__ = ["ExplainService", "Explainer"]


class Explainer(ExplainService):
    """One instance per server process; it holds the cache and the session spend.

    Uses the real Claude SDK client and caches explanations under
    `settings.cache_dir / "explain"`. Methods (all inherited from `ExplainService`):

    - `status() -> ExplainStatus`
    - `update_settings(settings: ExplainSettings) -> ExplainStatus`
    - `estimate(request: ExplainRequest, bundle: ResultBundle) -> ExplainEstimate`:
      cost estimate for explaining the page's latest result (no API call);
    - `explain(request: ExplainRequest, bundle: ResultBundle) -> ExplainResponse`: raises
      `AnalysisNotReady` when the page has no result yet, `AiUnavailable` without credentials,
      `AiCapReached` when the call would exceed the session cap, and `AiFailed` when the API
      call fails.
    """

    def __init__(self, *, model: str, session_cap_usd: float) -> None:
        super().__init__(
            model=model,
            session_cap_usd=session_cap_usd,
            cache_dir=get_settings().cache_dir / "explain",
        )
