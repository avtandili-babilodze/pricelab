"""The one Claude API call, its credentials check, and the mapping of its failures.

Everything that touches the `anthropic` SDK lives here, written from the `claude-api` skill
(Python README, error codes, prompt caching, refusal fallbacks):

- Client: `anthropic.Anthropic()` with no key argument, so the SDK resolves credentials itself,
  in its documented order: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, an `ant auth login` profile,
  workload identity federation. The key stays inside the SDK client; this module never reads,
  logs or returns it.
- Request: the fixed system prompt as one text block with `cache_control` (prompt caching:
  repeat calls within 5 minutes read it at a fraction of the price), one user message, a fixed
  `max_tokens` (it also bounds the model's thinking, which counts as output), and
  `output_config.effort = "low"`: a short, faithful summary of given numbers does not need deep
  reasoning, and lower effort means fewer billed thinking tokens. On the models the skill marks
  for it, the server-side refusal fallback (`fallbacks="default"`, beta header
  `server-side-fallback-2026-07-01`) re-runs a policy-declined request on another model.
- Errors: the SDK already retries connection errors, 429, 5xx and overload (`max_retries`), so
  there is no retry loop here. What still fails is mapped to `AiUnavailable` (credentials
  rejected) or `AiFailed` (everything else) with a message a shop manager can act on.

`client_factory` and the client object are injected by the caller, so tests use a fake client
and never make a network call.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pricelab.errors import AiFailed, AiUnavailable, PriceLabError
from pricelab.explain.pricing import TokenUsage, model_info, usage_cost
from pricelab.explain.prompt import SYSTEM_PROMPT

log = logging.getLogger(__name__)

MAX_OUTPUT_TOKENS = 4000
"""Cap on output tokens, thinking included. The prompt allows at most 230 words: about 320 tokens
in English, and several times that in Georgian (a Georgian letter can take more than one token);
low-effort thinking adds a few hundred more. 4,000 leaves room for the longest Georgian reply, so
a reply is not cut off and billed for nothing. The bill follows the actual reply length; the cap
only sets the worst case reserved against the session spend cap before the call."""

EFFORT = "low"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
REQUEST_TIMEOUT_SECONDS = 90.0
MAX_RETRIES = 2

NO_CREDENTIALS = (
    "No Claude API credentials found. Run `ant auth login` (browser sign-in), or put "
    "ANTHROPIC_API_KEY=<your key> in the .env file in the project folder and restart PriceLab."
)
BROKEN_CREDENTIALS = (
    "Claude credentials are configured but could not be loaded (check ANTHROPIC_PROFILE / "
    "ANTHROPIC_CONFIG_DIR, or run `ant auth login` again)."
)
NO_SDK = "The `anthropic` Python package is not installed, so AI explanations are off."

_SECRET_ENV_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_IDENTITY_TOKEN")

ClientFactory = Callable[[], Any]
"""Returns an object with the SDK's `messages.create` and `beta.messages.create`."""


@dataclass(frozen=True)
class CredentialCheck:
    """Whether credentials are configured. `source` names where they come from, never the value."""

    available: bool
    reason: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class ClaudeReply:
    """What the service needs from one response."""

    text: str
    model: str
    stop_reason: str | None
    refusal_category: str | None
    usage: tuple[TokenUsage, ...]
    request_id: str | None

    @property
    def cost_usd(self) -> float:
        return sum(usage_cost(part) for part in self.usage)

    @property
    def prompt_tokens(self) -> int:
        return sum(part.prompt_tokens for part in self.usage)

    @property
    def output_tokens(self) -> int:
        return sum(part.output_tokens for part in self.usage)


def make_client() -> Any:
    """The real SDK client, resolving credentials from the environment (see module docstring)."""
    try:
        import anthropic
    except ImportError as exc:
        raise AiUnavailable(NO_SDK) from exc
    try:
        return anthropic.Anthropic(timeout=REQUEST_TIMEOUT_SECONDS, max_retries=MAX_RETRIES)
    except anthropic.AnthropicError as exc:  # e.g. CredentialsError: a broken profile setup
        raise AiUnavailable(BROKEN_CREDENTIALS) from exc


def check_credentials(client_factory: ClientFactory = make_client) -> CredentialCheck:
    """Build a client (no network call) and see whether the SDK found any credential."""
    try:
        client = client_factory()
    except AiUnavailable as exc:
        return CredentialCheck(available=False, reason=exc.message)
    try:
        if getattr(client, "api_key", None):
            source = "ANTHROPIC_API_KEY"
        elif getattr(client, "auth_token", None):
            source = "ANTHROPIC_AUTH_TOKEN"
        elif getattr(client, "credentials", None) is not None:
            source = "ant auth login profile or workload identity"
        else:
            return CredentialCheck(available=False, reason=NO_CREDENTIALS)
        return CredentialCheck(available=True, source=source)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def build_request(model: str, message: str) -> dict[str, Any]:
    """Keyword arguments of `messages.create` (without the fallback options)."""
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": message}],
    }
    info = model_info(model)
    if info is None or info.supports_effort:
        request["output_config"] = {"effort": EFFORT}
    return request


def call_claude(client: Any, model: str, message: str) -> ClaudeReply:
    """Send one explanation request. Raises `AiUnavailable` or `AiFailed` on API failures."""
    request = build_request(model, message)
    info = model_info(model)
    try:
        if info is not None and info.supports_server_fallback:
            response = client.beta.messages.create(
                **request, betas=[FALLBACK_BETA], fallbacks="default"
            )
        else:
            response = client.messages.create(**request)
    except Exception as exc:
        mapped = map_api_error(exc, model)
        if mapped is None:
            raise
        raise mapped from exc
    return parse_reply(response, model)


_EMPHASIS = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.DOTALL)
_HEADING = re.compile(r"^#{1,6}[ \t]+", re.MULTILINE)


def plain_prose(text: str) -> str:
    """The reply without stray Markdown emphasis or heading marks.

    The prompt asks for plain prose with no Markdown, and the panel shows the text as typed, so a
    bolded word would appear with its asterisks. Models still bold a word now and then (a live
    Georgian reply did), so `**word**` / `__word__` keep the word and lose the marks, and a
    leading "# " on a line is dropped. Single `*` and `_` are left alone: they can be real
    characters (a product name, a formula).
    """
    return _HEADING.sub("", _EMPHASIS.sub(r"\2", text))


def parse_reply(response: Any, requested_model: str) -> ClaudeReply:
    """Read the text blocks, stop reason and usage by field (responses may grow new fields)."""
    blocks = getattr(response, "content", None) or []
    text = "".join(
        str(getattr(block, "text", ""))
        for block in blocks
        if getattr(block, "type", None) == "text"
    ).strip()
    served = getattr(response, "model", None) or requested_model
    stop_details = getattr(response, "stop_details", None)
    return ClaudeReply(
        text=plain_prose(text),
        model=served,
        stop_reason=getattr(response, "stop_reason", None),
        refusal_category=getattr(stop_details, "category", None) if stop_details else None,
        usage=_usage_parts(getattr(response, "usage", None), served),
        request_id=getattr(response, "_request_id", None),
    )


def _usage_parts(usage: Any, served_model: str) -> tuple[TokenUsage, ...]:
    """Billed attempts. With a fallback, `usage.iterations` lists every attempt and its model
    (the top-level counts then cover only the last one); otherwise the top level is the call."""
    if usage is None:
        return ()
    iterations = getattr(usage, "iterations", None)
    records = list(iterations) if iterations else [usage]
    return tuple(
        TokenUsage(
            model=getattr(record, "model", None) or served_model,
            input_tokens=int(getattr(record, "input_tokens", 0) or 0),
            cache_write_tokens=int(getattr(record, "cache_creation_input_tokens", 0) or 0),
            cache_read_tokens=int(getattr(record, "cache_read_input_tokens", 0) or 0),
            output_tokens=int(getattr(record, "output_tokens", 0) or 0),
        )
        for record in records
    )


def redact_secrets(text: str) -> str:
    """Remove any credential value that might have found its way into a message."""
    for name in _SECRET_ENV_VARS:
        secret = os.environ.get(name)
        if secret and len(secret) >= 8:
            text = text.replace(secret, "[redacted]")
    return text


def map_api_error(exc: BaseException, model: str) -> PriceLabError | None:
    """The user-facing error for an SDK exception (None: not an SDK error, re-raise it).

    Most specific class first, as the skill's error guide asks: the SDK has one class per HTTP
    status, and several are subclasses of others (a 529 overload is a 5xx server error; a
    timeout is a connection error; the monthly spend limit is a 429).
    """
    try:
        import anthropic
    except ImportError:
        return None
    if not isinstance(exc, anthropic.AnthropicError):
        return None
    status = getattr(exc, "status_code", None)
    log.warning(
        "Claude API call failed: %s (HTTP %s, request id %s)",
        type(exc).__name__,
        status,
        getattr(exc, "request_id", None),
    )
    if isinstance(exc, anthropic.AuthenticationError):
        return AiUnavailable(
            "The Claude API rejected the credentials (401). Run `ant auth login` again, or check "
            "ANTHROPIC_API_KEY in the .env file."
        )
    if isinstance(exc, anthropic.PermissionDeniedError):
        return AiUnavailable(
            f"These Claude credentials are not allowed to use '{model}' (403). Check the "
            "account's access in the Claude Console, or choose another model."
        )
    if isinstance(exc, anthropic.NotFoundError):
        return AiFailed(
            f"The model '{model}' is not available to this account (404). Choose another model "
            "in the AI settings."
        )
    if isinstance(exc, anthropic.EnforcedSpendLimitReachedError):
        return AiFailed(
            "The Anthropic account has reached its monthly spend limit (429). Explanations work "
            "again when the limit resets or is raised in the Claude Console."
        )
    if isinstance(exc, anthropic.RateLimitError):
        return AiFailed(
            "The Claude API is rate-limiting requests (429), even after automatic retries. "
            "Wait a minute and try again."
        )
    if isinstance(exc, anthropic.OverloadedError):
        return AiFailed(
            "The Claude API is overloaded right now (529). Try again in a few minutes, or choose "
            "a smaller model in the AI settings."
        )
    if isinstance(exc, anthropic.GatewayTimeoutError | anthropic.APITimeoutError):
        return AiFailed("The Claude API timed out, even after automatic retries. Try again.")
    if isinstance(exc, anthropic.InternalServerError):
        return AiFailed(f"The Claude API had a server error ({status}). Try again later.")
    if isinstance(exc, anthropic.BadRequestError):
        detail = redact_secrets(str(getattr(exc, "message", "")))[:200]
        return AiFailed(f"The Claude API rejected the request (400): {detail}")
    if isinstance(exc, anthropic.APIStatusError):
        if status == 402:
            return AiFailed(
                "The Anthropic account has a billing problem (402), for example no credit left. "
                "Check Plans & Billing in the Claude Console."
            )
        return AiFailed(f"The Claude API returned an error (HTTP {status}). Try again later.")
    if isinstance(exc, anthropic.APIConnectionError):
        return AiFailed(
            "Could not reach the Claude API. Check the internet connection and try again."
        )
    return AiFailed("The Claude API call failed unexpectedly. Try again.")
