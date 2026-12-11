"""The explain flow with a fake Claude client: caching, cost, the session cap and availability.

No test here calls the real API (it would cost money).
"""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import numpy as np
import pytest

from pricelab.errors import AiCapReached, AiFailed, AiUnavailable, AnalysisNotReady, InvalidInput
from pricelab.explain import Explainer
from pricelab.explain.claude import MAX_OUTPUT_TOKENS, NO_CREDENTIALS, CredentialCheck
from pricelab.explain.pricing import TokenUsage, upper_bound_cost, usage_cost
from pricelab.explain.prompt import estimate_prompt_tokens
from pricelab.explain.service import ExplainService
from pricelab.schema import ExplainRequest, ExplainSettings
from tests.explain.example_bundles import empty_bundle, full_bundle
from tests.explain.fake_claude import FakeClient, response, usage

MODEL = "claude-opus-5-5"


def available() -> CredentialCheck:
    return CredentialCheck(available=True, source="test")


def make_service(
    client: FakeClient,
    tmp_path: Path,
    *,
    cap: float = 1.0,
    model: str = MODEL,
    probe: Any = available,
) -> ExplainService:
    return ExplainService(
        model=model,
        session_cap_usd=cap,
        cache_dir=tmp_path / "explain",
        client_factory=lambda: client,
        credential_probe=probe,
    )


def request(page: str = "drivers", language: str = "en") -> ExplainRequest:
    return ExplainRequest(dataset_id="a1b2c3d4e5f6", page=page, language=language)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- happy path and cost


def test_explain_returns_text_and_the_exact_cost(tmp_path: Path) -> None:
    client = FakeClient()
    service = make_service(client, tmp_path)
    result = service.explain(request(), full_bundle())

    # usage(): 1000 uncached + 900 written to cache, 300 out, at $4 / $20 per MTok.
    expected = (4.0 * 1000 + 1.25 * 4.0 * 900 + 20.0 * 300) / 1e6
    assert result.cost_usd == pytest.approx(expected)
    assert result.session_spent_usd == pytest.approx(expected)
    assert result.input_tokens == 1900  # total prompt size, cached parts included
    assert result.output_tokens == 300
    assert result.cached is False
    assert result.text.startswith("These results come from simulated data")
    assert client.n_calls == 1


def test_second_identical_call_is_free_and_makes_no_api_call(tmp_path: Path) -> None:
    client = FakeClient()
    service = make_service(client, tmp_path)
    first = service.explain(request(), full_bundle())
    estimate = service.estimate(request(), full_bundle())
    second = service.explain(request(), full_bundle())

    assert client.n_calls == 1
    assert estimate.cached is True
    assert estimate.estimated_cost_usd == 0.0
    assert second.cached is True
    assert second.cost_usd == 0.0
    assert second.text == first.text
    assert second.session_spent_usd == pytest.approx(first.cost_usd)


def test_cache_survives_a_restart(tmp_path: Path) -> None:
    make_service(FakeClient(), tmp_path).explain(request(), full_bundle())
    client = FakeClient()
    restarted = make_service(client, tmp_path)
    result = restarted.explain(request(), full_bundle())
    assert result.cached is True
    assert client.n_calls == 0
    assert restarted.status().session_spent_usd == 0.0  # a new session starts at zero


def test_language_model_and_numbers_each_change_the_cache_key(tmp_path: Path) -> None:
    client = FakeClient()
    service = make_service(client, tmp_path)
    bundle = full_bundle()
    service.explain(request(language="en"), bundle)
    service.explain(request(language="ka"), bundle)
    service.update_settings(ExplainSettings(model="claude-haiku-5-5", session_cap_usd=1.0))
    service.explain(request(language="en"), bundle)
    assert bundle.drivers is not None
    bundle.drivers.models[-1].estimates[0].estimate -= 0.1  # a new result
    service.explain(request(language="en"), bundle)
    assert client.n_calls == 4


def test_unreadable_cache_file_is_a_miss(tmp_path: Path) -> None:
    make_service(FakeClient(), tmp_path).explain(request(), full_bundle())
    for path in (tmp_path / "explain").glob("*.json"):
        path.write_text("{not json", "utf-8")
    client = FakeClient()
    result = make_service(client, tmp_path).explain(request(), full_bundle())
    assert result.cached is False
    assert client.n_calls == 1


def test_fallback_attempts_are_all_billed_at_their_own_model_prices(tmp_path: Path) -> None:
    declined = usage(input_tokens=2000, cache_write=0, output_tokens=0, model=MODEL)
    served = usage(
        input_tokens=2000,
        cache_write=0,
        output_tokens=400,
        model="claude-opus-4-8",
        kind="fallback_message",
    )

    def responder(kwargs: dict[str, Any]) -> Any:
        return response(model="claude-opus-4-8", iterations=[declined, served])

    client = FakeClient(responder=responder)
    result = make_service(client, tmp_path).explain(request(), full_bundle())
    expected = (4.0 * 2000) / 1e6 + (5.0 * 2000 + 25.0 * 400) / 1e6
    assert result.cost_usd == pytest.approx(expected)
    assert result.model == "claude-opus-4-8"  # the model that actually wrote the text


# --------------------------------------------------------------------------- estimate and cap


def test_estimate_is_an_upper_bound_priced_from_the_skill_table(tmp_path: Path) -> None:
    service = make_service(FakeClient(), tmp_path)
    estimate = service.estimate(request(), full_bundle())
    assert estimate.model == MODEL
    assert estimate.max_output_tokens == MAX_OUTPUT_TOKENS
    assert estimate.estimated_cost_usd == pytest.approx(
        (1.25 * 4.0 * estimate.input_tokens + 20.0 * MAX_OUTPUT_TOKENS) / 1e6, abs=1e-6
    )
    assert estimate.cached is False
    assert estimate.within_cap is True
    assert 1000 < estimate.input_tokens < 8000


def test_cap_refuses_a_call_that_could_exceed_it(tmp_path: Path) -> None:
    client = FakeClient()
    service = make_service(client, tmp_path, cap=0.01)
    estimate = service.estimate(request(), full_bundle())
    assert estimate.within_cap is False
    with pytest.raises(AiCapReached, match="session cap"):
        service.explain(request(), full_bundle())
    assert client.n_calls == 0
    assert service.status().session_spent_usd == 0.0


def test_cap_allows_calls_until_the_remaining_budget_is_too_small(tmp_path: Path) -> None:
    client = FakeClient()
    probe = make_service(FakeClient(), tmp_path / "probe")
    bound = probe.estimate(request(), full_bundle()).estimated_cost_usd
    first_cost = (4.0 * 1000 + 1.25 * 4.0 * 900 + 20.0 * 300) / 1e6  # the fake's usage
    # Room for the first call's bound; afterwards less than one bound is left.
    service = make_service(client, tmp_path, cap=bound + 0.5 * first_cost)
    first = service.explain(request(language="en"), full_bundle())
    assert first.cost_usd == pytest.approx(first_cost)
    assert service.estimate(request(language="ka"), full_bundle()).within_cap is False
    with pytest.raises(AiCapReached):
        service.explain(request(language="ka"), full_bundle())
    service.update_settings(ExplainSettings(model=MODEL, session_cap_usd=1.0))
    service.explain(request(language="ka"), full_bundle())
    assert client.n_calls == 2


def test_session_spend_never_exceeds_the_cap(tmp_path: Path) -> None:
    """Replies as large as the bounds allow: the spend stays below the cap in every session.

    The fake reports a prompt exactly as large as the estimate (the worst case the bound
    covers), a random part of it written to the cache, and up to `max_tokens` of output.
    """
    rng = np.random.default_rng(7)
    pages = ["drivers", "best_price", "competitor_forecast", "accuracy"]
    for session in range(20):

        def responder(kwargs: dict[str, Any], rng: np.random.Generator = rng) -> Any:
            prompt = estimate_prompt_tokens(kwargs["messages"][0]["content"])
            written = int(rng.integers(0, prompt + 1))
            return response(
                top_usage=usage(
                    input_tokens=prompt - written,
                    cache_write=written,
                    output_tokens=int(rng.integers(1, MAX_OUTPUT_TOKENS + 1)),
                )
            )

        cap = float(rng.uniform(0.05, 0.6))
        service = make_service(FakeClient(responder=responder), tmp_path / str(session), cap=cap)
        for page in pages:
            for language in ("en", "ka"):
                with contextlib.suppress(AiCapReached):
                    service.explain(request(page, language), full_bundle())
                assert service.status().session_spent_usd <= cap + 1e-12


def test_concurrent_identical_requests_pay_once(tmp_path: Path) -> None:
    client = FakeClient(delay_seconds=0.2)
    service = make_service(client, tmp_path)
    bundle = full_bundle()
    results: list[Any] = []

    def worker() -> None:
        results.append(service.explain(request(), bundle))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert client.n_calls == 1
    assert sum(not r.cached for r in results) == 1
    assert len({r.text for r in results}) == 1


# ------------------------------------------------------------------- availability and settings


def test_no_credentials_status_and_errors(tmp_path: Path) -> None:
    client = FakeClient()
    service = make_service(
        client, tmp_path, probe=lambda: CredentialCheck(available=False, reason=NO_CREDENTIALS)
    )
    status = service.status()
    assert status.available is False
    assert status.reason is not None
    assert "ant auth login" in status.reason
    assert "ANTHROPIC_API_KEY" in status.reason
    with pytest.raises(AiUnavailable):
        service.explain(request(), full_bundle())
    # The free estimate still works, so the UI can show the price.
    assert service.estimate(request(), full_bundle()).estimated_cost_usd > 0
    assert client.n_calls == 0


def test_missing_result_is_not_ready(tmp_path: Path) -> None:
    service = make_service(FakeClient(), tmp_path)
    with pytest.raises(AnalysisNotReady):
        service.estimate(request(), empty_bundle())
    with pytest.raises(AnalysisNotReady):
        service.explain(request(), empty_bundle())


def test_update_settings_validates_the_model_id(tmp_path: Path) -> None:
    service = make_service(FakeClient(), tmp_path)
    with pytest.raises(InvalidInput, match="claude-opus-5-5"):
        service.update_settings(ExplainSettings(model="gpt-4", session_cap_usd=1.0))
    status = service.update_settings(ExplainSettings(model="claude-haiku-5-5", session_cap_usd=0.5))
    assert status.model == "claude-haiku-5-5"
    assert status.session_cap_usd == 0.5


def test_unknown_configured_model_is_unavailable(tmp_path: Path) -> None:
    service = make_service(FakeClient(), tmp_path, model="claude-imaginary-9")
    status = service.status()
    assert status.available is False
    assert status.reason is not None
    assert "claude-imaginary-9" in status.reason
    # Its estimate uses the most expensive known prices (conservative).
    estimate = service.estimate(request(), full_bundle())
    assert estimate.estimated_cost_usd == pytest.approx(
        upper_bound_cost(
            "claude-fable-5-1",
            prompt_tokens=estimate.input_tokens,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        ),
        abs=1e-6,
    )


def test_credentials_check_is_reused_for_a_short_time(tmp_path: Path) -> None:
    calls = 0
    now = 0.0

    def probe() -> CredentialCheck:
        nonlocal calls
        calls += 1
        return available()

    service = ExplainService(
        model=MODEL,
        session_cap_usd=1.0,
        cache_dir=None,
        client_factory=FakeClient,
        credential_probe=probe,
        clock=lambda: now,
    )
    service.status()
    service.status()
    assert calls == 1
    now = 31.0
    service.status()
    assert calls == 2


def test_public_explainer_keeps_its_signature_and_uses_the_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pricelab import settings as settings_module

    monkeypatch.setenv("PRICELAB_DATA_DIR", str(tmp_path))
    settings_module.get_settings.cache_clear()
    try:
        explainer = Explainer(model=MODEL, session_cap_usd=0.75)
        status = explainer.status()
        assert status.model == MODEL
        assert status.session_cap_usd == 0.75
        assert explainer._cache._directory == tmp_path / "cache" / "explain"
    finally:
        settings_module.get_settings.cache_clear()


def test_usage_cost_helper_matches_the_formula() -> None:
    part = TokenUsage(
        model="claude-sonnet-5-5",
        input_tokens=10,
        cache_write_tokens=20,
        cache_read_tokens=30,
        output_tokens=40,
    )
    assert usage_cost(part) == pytest.approx(
        (2.0 * 10 + 1.25 * 2.0 * 20 + 0.10 * 30 + 10.0 * 40) / 1e6
    )


# --------------------------------------------------------------------------- bad replies


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (response(stop_reason="refusal", refusal_category="cyber"), "declined"),
        (response(stop_reason="max_tokens"), "cut off"),
        (response(text=""), "empty"),
    ],
)
def test_bad_replies_fail_are_billed_and_not_cached(
    tmp_path: Path, reply: Any, message: str
) -> None:
    client = FakeClient(responder=lambda kwargs: reply)
    service = make_service(client, tmp_path)
    with pytest.raises(AiFailed, match=message):
        service.explain(request(), full_bundle())
    assert service.status().session_spent_usd > 0  # the attempt was billed
    with pytest.raises(AiFailed):
        service.explain(request(), full_bundle())  # not cached: it calls again
    assert client.n_calls == 2


def test_rejected_credentials_make_ai_unavailable_for_a_while(tmp_path: Path) -> None:
    request_401 = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    rejection = anthropic.AuthenticationError(
        "invalid x-api-key", response=httpx2.Response(401, request=request_401), body=None
    )
    now = 0.0

    def responder(kwargs: dict[str, Any]) -> Any:
        raise rejection

    service = ExplainService(
        model=MODEL,
        session_cap_usd=1.0,
        cache_dir=tmp_path,
        client_factory=lambda: FakeClient(responder=responder),
        credential_probe=available,
        clock=lambda: now,
    )
    with pytest.raises(AiUnavailable, match="rejected the credentials"):
        service.explain(request(), full_bundle())
    status = service.status()
    assert status.available is False
    assert status.reason is not None
    assert "rejected the credentials" in status.reason
    assert status.session_spent_usd == 0.0  # the reservation was released
    now = 301.0
    assert service.status().available is True  # checked again after the hold
    with pytest.raises(AiUnavailable):
        service.explain(request(), full_bundle())
    service.update_settings(ExplainSettings(model=MODEL, session_cap_usd=1.0))
    assert service.status().available is True  # new settings clear the hold
