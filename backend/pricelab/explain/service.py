"""The explanation service: availability, cost estimate, session cap, cache, and the call.

Flow of one explanation:

    result bundle --summaries--> numbers-only summary --prompt--> user message
        --cache key--> cached?  yes: return it (free)
                                no:  reserve the cost upper bound against the session cap,
                                     call Claude, record the actual cost from `usage`, cache.

Session cap (a hard budget): with S the spend so far, R the reservations of calls in flight, C
the cap and U the upper-bound cost of the new call, the call is allowed only if S + R + U <= C.
Because the actual cost of a call is at most its U (see `pricing`), S never exceeds C, even
when several explanations run at the same time. (The one exception, a refusal followed by a
server-side fallback on another model, is described in `pricing`.)

Concurrency: FastAPI runs these methods on worker threads. One lock protects the spend and the
reservations; a per-key lock makes simultaneous identical requests wait for the first one and
then read its cached answer, instead of paying twice.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pricelab.errors import AiCapReached, AiFailed, AiUnavailable, InvalidInput
from pricelab.explain.cache import CachedExplanation, ExplanationCache, cache_key
from pricelab.explain.claude import (
    MAX_OUTPUT_TOKENS,
    ClaudeReply,
    ClientFactory,
    CredentialCheck,
    call_claude,
    check_credentials,
    make_client,
)
from pricelab.explain.pricing import known_model_ids, model_info, upper_bound_cost
from pricelab.explain.prompt import estimate_prompt_tokens, user_message
from pricelab.explain.summaries import build_summary
from pricelab.schema import (
    ExplainEstimate,
    ExplainRequest,
    ExplainResponse,
    ExplainSettings,
    ExplainStatus,
    ResultBundle,
)

log = logging.getLogger(__name__)

CredentialProbe = Callable[[], CredentialCheck]

_CREDENTIAL_TTL_SECONDS = 30.0
"""How long a credentials check is reused: `status()` backs the health check, which the UI polls."""
_REJECTION_HOLD_SECONDS = 300.0
"""After the API rejects the credentials, report AI as unavailable (with the reason) this long,
instead of offering a button that is known to fail. Changing the settings clears it."""
_EPSILON_USD = 1e-9


class _Prepared:
    """Everything derived from one request before any money is spent."""

    def __init__(self, request: ExplainRequest, bundle: ResultBundle, model: str) -> None:
        self.request = request
        self.model = model
        self.summary: dict[str, Any] = build_summary(request.page, bundle)
        self.message = user_message(request.page, request.language, self.summary)
        self.key = cache_key(self.summary, request.language, model)
        self.prompt_tokens = estimate_prompt_tokens(self.message)
        self.max_cost_usd = upper_bound_cost(
            model, prompt_tokens=self.prompt_tokens, max_output_tokens=MAX_OUTPUT_TOKENS
        )


class ExplainService:
    """Explanations with injected dependencies (the public `Explainer` wires in the real ones).

    - `cache_dir`: where finished explanations are stored (None = memory only);
    - `client_factory`: builds the SDK client (tests pass a fake: no network, no cost);
    - `credential_probe`: says whether credentials are configured.
    """

    def __init__(
        self,
        *,
        model: str,
        session_cap_usd: float,
        cache_dir: Path | None,
        client_factory: ClientFactory = make_client,
        credential_probe: CredentialProbe | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model = model
        self._cap_usd = float(session_cap_usd)
        self._spent_usd = 0.0
        self._reserved_usd = 0.0
        self._cache = ExplanationCache(cache_dir)
        self._client_factory = client_factory
        self._client: Any = None
        self._probe = credential_probe or (lambda: check_credentials(client_factory))
        self._clock = clock
        self._checked: tuple[float, CredentialCheck] | None = None
        self._rejected: tuple[float, str] | None = None
        self._lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}

    # ------------------------------------------------------------------ public API

    def status(self) -> ExplainStatus:
        reason = self._unavailable_reason()
        with self._lock:
            return ExplainStatus(
                available=reason is None,
                reason=reason,
                model=self._model,
                session_spent_usd=round(self._spent_usd, 6),
                session_cap_usd=self._cap_usd,
            )

    def update_settings(self, settings: ExplainSettings) -> ExplainStatus:
        if model_info(settings.model) is None:
            raise InvalidInput(
                f"Unknown Claude model id '{settings.model}'. Choose one of: "
                + ", ".join(known_model_ids())
                + "."
            )
        with self._lock:
            self._model = settings.model
            self._cap_usd = float(settings.session_cap_usd)
            self._rejected = None
        return self.status()

    def estimate(self, request: ExplainRequest, bundle: ResultBundle) -> ExplainEstimate:
        """Cost estimate for explaining the page's latest result (no API call)."""
        prepared = _Prepared(request, bundle, self._current_model())
        cached = self._cache.get(prepared.key) is not None
        cost = 0.0 if cached else prepared.max_cost_usd
        with self._lock:
            spent, cap = self._spent_usd, self._cap_usd
            within = cached or spent + self._reserved_usd + cost <= cap + _EPSILON_USD
        return ExplainEstimate(
            page=request.page,
            language=request.language,
            model=prepared.model,
            input_tokens=prepared.prompt_tokens,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            estimated_cost_usd=round(cost, 6),
            cached=cached,
            session_spent_usd=round(spent, 6),
            session_cap_usd=cap,
            within_cap=within,
        )

    def explain(self, request: ExplainRequest, bundle: ResultBundle) -> ExplainResponse:
        """Explain the page's latest result.

        Raises `AnalysisNotReady` when the page has no result yet, `AiUnavailable` without
        credentials, `AiCapReached` when the call would exceed the session cap, and `AiFailed`
        when the API call fails.
        """
        reason = self._unavailable_reason()
        if reason is not None:
            raise AiUnavailable(reason)
        prepared = _Prepared(request, bundle, self._current_model())
        with self._key_lock(prepared.key):
            hit = self._cache.get(prepared.key)
            if hit is not None:
                return self._response(hit, cached=True, cost_usd=0.0)
            reply = self._paid_call(prepared)
            entry = CachedExplanation(
                page=request.page,
                language=request.language,
                requested_model=prepared.model,
                model=reply.model,
                text=reply.text,
                input_tokens=reply.prompt_tokens,
                output_tokens=reply.output_tokens,
                cost_usd=reply.cost_usd,
                created_at=datetime.now(UTC),
            )
            self._cache.put(prepared.key, entry)
            return self._response(entry, cached=False, cost_usd=reply.cost_usd)

    # ------------------------------------------------------------------ internals

    def _current_model(self) -> str:
        with self._lock:
            return self._model

    def _unavailable_reason(self) -> str | None:
        model = self._current_model()
        if model_info(model) is None:
            return (
                f"The configured model '{model}' is not a known Claude model id; choose one in "
                "the AI settings."
            )
        with self._lock:
            rejected = self._rejected
        if rejected is not None and self._clock() < rejected[0]:
            return rejected[1]
        check = self._credentials()
        return None if check.available else (check.reason or "Claude credentials are missing.")

    def _credentials(self) -> CredentialCheck:
        now = self._clock()
        with self._lock:
            if self._checked is not None and now - self._checked[0] < _CREDENTIAL_TTL_SECONDS:
                return self._checked[1]
        check = self._probe()
        with self._lock:
            self._checked = (now, check)
        return check

    def _key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def _paid_call(self, prepared: _Prepared) -> ClaudeReply:
        """Reserve the upper bound, call, then book the actual cost (also for failed replies)."""
        self._reserve(prepared.max_cost_usd)
        actual = 0.0
        try:
            reply = call_claude(self._get_client(), prepared.model, prepared.message)
            actual = reply.cost_usd
        except AiUnavailable as exc:
            self._drop_client(rejection=exc.message)
            raise
        finally:
            self._settle(prepared.max_cost_usd, actual)
        if reply.stop_reason == "refusal":
            log.warning("Claude declined the explanation (category %s)", reply.refusal_category)
            raise AiFailed(
                "Claude declined to explain these results. Nothing in them should need that; "
                "try again, or choose another model in the AI settings."
            )
        if not reply.text:
            raise AiFailed("Claude returned an empty explanation. Try again.")
        if reply.stop_reason == "max_tokens":
            raise AiFailed(
                "The explanation was cut off at the length limit before it was finished. "
                "Try again (the cost of this attempt is counted in the session spend)."
            )
        return reply

    def _reserve(self, amount: float) -> None:
        with self._lock:
            remaining = self._cap_usd - self._spent_usd - self._reserved_usd
            if amount > remaining + _EPSILON_USD:
                raise AiCapReached(
                    f"This explanation could cost up to ${amount:.3f}, but only "
                    f"${max(remaining, 0.0):.3f} of the ${self._cap_usd:.2f} session cap is left. "
                    "Raise the cap in the AI settings or restart PriceLab to start a new session."
                )
            self._reserved_usd += amount

    def _settle(self, reserved: float, actual: float) -> None:
        with self._lock:
            self._reserved_usd = max(self._reserved_usd - reserved, 0.0)
            self._spent_usd += actual

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                self._client = self._client_factory()
            return self._client

    def _drop_client(self, *, rejection: str) -> None:
        """Forget the client (build a fresh one next time) and remember why it failed."""
        with self._lock:
            self._client = None
            self._checked = None
            self._rejected = (self._clock() + _REJECTION_HOLD_SECONDS, rejection)

    def _response(
        self, entry: CachedExplanation, *, cached: bool, cost_usd: float
    ) -> ExplainResponse:
        with self._lock:
            spent = self._spent_usd
        return ExplainResponse(
            text=entry.text,
            language=entry.language,
            model=entry.model,
            cached=cached,
            input_tokens=entry.input_tokens,
            output_tokens=entry.output_tokens,
            cost_usd=round(cost_usd, 6),
            session_spent_usd=round(spent, 6),
        )
