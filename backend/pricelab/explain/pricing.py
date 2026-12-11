"""Claude model prices, per-model request options, and the cost arithmetic of one explanation.

Prices are the Claude API's first-party rates in US dollars per million tokens (MTok), copied
from the `claude-api` skill's model table (cached 2026-11-03). Prompt caching, from the same
skill: writing a 5-minute cache entry costs 1.25 times the input price, and reading one costs
the model's (much lower) cache-read price.

Cost of one call, from the token counts in the response's `usage`:

    cost = (p_in * input + 1.25 * p_in * cache_write + p_read * cache_read + p_out * output) / 10^6

Upper bound before the call (`upper_bound_cost`): price every prompt token at the most
expensive input rate (a cache write, 1.25 * p_in) and the output at its cap `max_tokens`.
Thinking tokens are billed as output and count towards `max_tokens`, so the cap bounds them too:

    cost_max = ( 1.25 * p_in * prompt_tokens_upper + p_out * max_tokens ) / 10^6

Then cost <= cost_max whenever `prompt_tokens_upper` really bounds the prompt size (see
`prompt.estimate_tokens`). One exception: when a model declines a request and the server-side
fallback re-runs it on another model, both attempts are billed. That needs a policy decline,
which numbers about prices should not trigger; the actual cost is still recorded exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

CACHE_WRITE_MULTIPLIER = 1.25
"""A 5-minute prompt-cache write costs this multiple of the input price."""

PER_MTOK = 1_000_000


@dataclass(frozen=True)
class ModelInfo:
    """Price and request options of one Claude model."""

    model_id: str
    name: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_read_usd_per_mtok: float
    supports_effort: bool = True
    """`output_config.effort` is accepted (all current models except Claude Haiku 4.5)."""
    supports_server_fallback: bool = False
    """The skill asks for the server-side refusal fallback on these models by default."""


def _model(
    model_id: str,
    name: str,
    price_in: float,
    price_out: float,
    *,
    cache_read: float | None = None,
    effort: bool = True,
    fallback: bool = False,
) -> ModelInfo:
    # Where the skill gives no special cache-read price, a read costs 0.1x the input price.
    read = cache_read if cache_read is not None else round(0.1 * price_in, 4)
    return ModelInfo(model_id, name, price_in, price_out, read, effort, fallback)


MODELS: dict[str, ModelInfo] = {
    info.model_id: info
    for info in (
        _model("claude-opus-5-5", "Claude Opus 5.5", 4.0, 20.0, cache_read=0.20, fallback=True),
        _model("claude-sonnet-5-5", "Claude Sonnet 5.5", 2.0, 10.0, cache_read=0.10, fallback=True),
        _model("claude-haiku-5-5", "Claude Haiku 5.5", 0.10, 0.50),
        _model("claude-fable-5-2", "Claude Fable 5.2", 8.0, 40.0, cache_read=0.20, fallback=True),
        _model("claude-mythos-5-2", "Claude Mythos 5.2", 8.0, 40.0, cache_read=0.20),
        _model("claude-fable-5-1", "Claude Fable 5.1", 10.0, 50.0, cache_read=0.25, fallback=True),
        _model("claude-mythos-5-1", "Claude Mythos 5.1", 10.0, 50.0, cache_read=0.25),
        _model("claude-fable-5", "Claude Fable 5", 10.0, 50.0),
        _model("claude-opus-5", "Claude Opus 5", 5.0, 25.0, fallback=True),
        _model("claude-opus-4-8", "Claude Opus 4.8", 5.0, 25.0),
        _model("claude-opus-4-7", "Claude Opus 4.7", 5.0, 25.0),
        _model("claude-opus-4-6", "Claude Opus 4.6", 5.0, 25.0),
        _model("claude-sonnet-5", "Claude Sonnet 5", 2.0, 10.0),
        _model("claude-sonnet-4-6", "Claude Sonnet 4.6", 3.0, 15.0),
        _model("claude-haiku-4-5", "Claude Haiku 4.5", 1.0, 5.0, effort=False),
    )
}
"""Every model id the skill lists, with its price. Settings accept only these ids."""

_MOST_EXPENSIVE = max(MODELS.values(), key=lambda m: (m.output_usd_per_mtok, m.input_usd_per_mtok))


def known_model_ids() -> list[str]:
    return list(MODELS)


def model_info(model_id: str) -> ModelInfo | None:
    return MODELS.get(model_id)


def pricing_for(model_id: str) -> ModelInfo:
    """The model's prices; for an unknown id, the most expensive known model (conservative)."""
    return MODELS.get(model_id, _MOST_EXPENSIVE)


@dataclass(frozen=True)
class TokenUsage:
    """Token counts of one billed attempt, as reported by the API's `usage` object."""

    model: str
    input_tokens: int = 0
    """Prompt tokens processed at the full input price (the uncached remainder)."""
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0

    @property
    def prompt_tokens(self) -> int:
        """Total prompt size: uncached + written to cache + read from cache."""
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens


def usage_cost(usage: TokenUsage) -> float:
    """Exact cost in US dollars of one attempt (formula in the module docstring)."""
    info = pricing_for(usage.model)
    dollars_times_mtok = (
        info.input_usd_per_mtok * usage.input_tokens
        + CACHE_WRITE_MULTIPLIER * info.input_usd_per_mtok * usage.cache_write_tokens
        + info.cache_read_usd_per_mtok * usage.cache_read_tokens
        + info.output_usd_per_mtok * usage.output_tokens
    )
    return dollars_times_mtok / PER_MTOK


def upper_bound_cost(model_id: str, *, prompt_tokens: int, max_output_tokens: int) -> float:
    """An upper bound on the cost of one call (formula in the module docstring)."""
    info = pricing_for(model_id)
    dollars_times_mtok = (
        CACHE_WRITE_MULTIPLIER * info.input_usd_per_mtok * prompt_tokens
        + info.output_usd_per_mtok * max_output_tokens
    )
    return dollars_times_mtok / PER_MTOK
