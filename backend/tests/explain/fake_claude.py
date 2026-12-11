"""A stand-in for the `anthropic` SDK client: records requests, returns canned responses.

It has the two methods the explainer uses, `messages.create` and `beta.messages.create`, and
answers with objects shaped like the SDK's (fields read by name), so no test touches the
network or spends money.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

DEFAULT_TEXT = (
    "These results come from simulated data. A 1% price cut raises TV sales by about 1.9% "
    "(95% interval 1.7% to 2.1%)."
)


def usage(
    *,
    input_tokens: int = 1000,
    cache_write: int = 900,
    cache_read: int = 0,
    output_tokens: int = 300,
    model: str | None = None,
    kind: str = "message",
) -> SimpleNamespace:
    return SimpleNamespace(
        type=kind,
        model=model,
        input_tokens=input_tokens,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
        output_tokens=output_tokens,
    )


def response(
    *,
    text: str = DEFAULT_TEXT,
    model: str = "claude-opus-5-5",
    stop_reason: str = "end_turn",
    top_usage: SimpleNamespace | None = None,
    iterations: list[SimpleNamespace] | None = None,
    refusal_category: str | None = None,
) -> SimpleNamespace:
    """A Messages API response: a (hidden) thinking block, then the text."""
    top = top_usage or usage()
    top.iterations = iterations
    content = [SimpleNamespace(type="thinking", thinking="", signature="sig")]
    if text:
        content.append(SimpleNamespace(type="text", text=text))
    stop_details = (
        SimpleNamespace(type="refusal", category=refusal_category, explanation=None)
        if stop_reason == "refusal"
        else None
    )
    return SimpleNamespace(
        id="msg_test",
        model=model,
        content=content,
        stop_reason=stop_reason,
        stop_details=stop_details,
        usage=top,
        _request_id="req_test",
    )


Responder = Callable[[dict[str, Any]], Any]


@dataclass
class FakeClient:
    """Answers every call with `responder(kwargs)`; raise inside it to simulate API errors."""

    responder: Responder = field(default=lambda kwargs: response(model=kwargs["model"]))
    delay_seconds: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)
    beta_calls: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._beta_create))

    @property
    def n_calls(self) -> int:
        return len(self.calls) + len(self.beta_calls)

    def _create(self, **kwargs: Any) -> Any:
        with self._lock:
            self.calls.append(kwargs)
        return self._answer(kwargs)

    def _beta_create(self, **kwargs: Any) -> Any:
        with self._lock:
            self.beta_calls.append(kwargs)
        return self._answer(kwargs)

    def _answer(self, kwargs: dict[str, Any]) -> Any:
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        return self.responder(kwargs)

    def last_request(self) -> dict[str, Any]:
        return (self.calls + self.beta_calls)[-1]
