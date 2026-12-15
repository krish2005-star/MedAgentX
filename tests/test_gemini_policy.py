import json
import logging
from ssl import SSLCertVerificationError
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import httpx
import pytest
from google.genai import _api_client
from google.genai.errors import ClientError, ServerError

from app.config import Settings
from app.gemini import GeminiTransport, ModelCalls, ModelResponse
from app.schemas import RoutedPlannerOutput, SpecialistOutput
from evaluation.pilot_quota import PILOT_MODEL

ASSESSMENT = {
    "specialist": "Gastroenterologist",
    "assessment": "Synthetic assessment",
    "rationale": "Synthetic rationale",
    "risk_level": "UNCERTAIN",
}


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def policy(invoker, *, attempts=3, budget=10, timeout=4, model="gemini-policy-fixture"):
    clock = FakeClock()
    settings = Settings(
        planner_model=model, api_key="offline-transport-fixture",
        max_attempts=attempts, request_timeout=timeout, run_budget=budget,
    )
    return ModelCalls(settings, invoker, budget, clock=clock, sleeper=clock.sleep, jitter=lambda a, b: a)


def assess(calls):
    return calls.invoke("Gastroenterology", "Synthetic prompt", "Static template", SpecialistOutput, lambda _: None)


def quota_error(*, delay=None, quota_id=None):
    details = []
    if delay is not None:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    if quota_id:
        details.append({
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": quota_id}],
        })
    return ClientError(429, {"error": {"message": "Mock limit", "details": details}})


def test_retry_is_bounded_and_budget_reduces_timeout():
    response = ModelResponse(ASSESSMENT)
    invoker = Mock(side_effect=[TimeoutError(), httpx.ConnectError("fixture"), response])
    calls = policy(invoker, budget=5)
    output, reason = assess(calls)
    assert output.specialist == "Gastroenterology"
    assert reason is None
    assert [call.args[0].timeout for call in invoker.call_args_list] == [4, 4, 3.5]
    stage = calls.stages["Gastroenterology"]
    assert stage["attempt_count"] == 3 and stage["retry_count"] == 2
    assert [attempt["reason"] for attempt in stage["attempts"]] == ["timeout", "transient_provider", None]
    assert [attempt.get("transport_reason") for attempt in stage["attempts"]] == [
        "network_timeout", "connection_or_protocol", None,
    ]
    assert all("http_status" not in attempt for attempt in stage["attempts"])
    assert stage["latency_seconds"] == 1.5


def test_returned_timeout_limit_is_not_reset_by_retries():
    invoker = Mock(side_effect=TimeoutError)
    calls = policy(invoker, attempts=2)
    assert assess(calls) == (None, "timeout")
    assert invoker.call_count == 2
    assert calls.stages["Gastroenterology"]["retry_count"] == 1


def test_insufficient_budget_for_backoff_stops():
    invoker = Mock(side_effect=ServerError(503, {"error": {"message": "offline fixture"}}))
    calls = policy(invoker, budget=0.25)
    assert assess(calls) == (None, "deadline")
    invoker.assert_called_once()
    assert invoker.call_args.args[0].timeout == 0.25
    assert "backoff_seconds" not in calls.stages["Gastroenterology"]["attempts"][0]


def test_budget_exhausted_during_provider_skips_next_stage():
    invoker = Mock()
    calls = policy(invoker, budget=1)

    def complete_after_budget(_):
        calls.clock.sleep(1.2)
        return ModelResponse(ASSESSMENT)

    invoker.side_effect = complete_after_budget
    assert assess(calls)[1] is None
    output, reason = calls.invoke("Neurology", "fixture", "static", SpecialistOutput, lambda _: None)
    assert (output, reason) == (None, None)
    invoker.assert_called_once()
    assert calls.stages["Neurology"]["attempt_count"] == 0
    assert calls.stages["Neurology"]["status"] == "skipped"


def test_short_provider_rate_hint_uses_provider_delay():
    invoker = Mock(side_effect=[quota_error(delay="1.25s"), ModelResponse(ASSESSMENT)])
    calls = policy(invoker)
    assert assess(calls)[1] is None
    assert calls.stages["Gastroenterology"]["attempts"][0]["backoff_seconds"] == 1.25


def test_identified_short_quota_window_retries_with_bounded_backoff():
    invoker = Mock(side_effect=[quota_error(quota_id="RequestsPerMinute"), ModelResponse(ASSESSMENT)])
    calls = policy(invoker)
    assert assess(calls)[1] is None
    assert calls.stages["Gastroenterology"]["attempts"][0]["backoff_seconds"] == 0.5


@pytest.mark.parametrize("error,reason", [
    (ClientError(401, {"error": {"message": "redacted"}}), "authentication"),
    (ClientError(403, {"error": {"message": "redacted"}}), "permission"),
    (ClientError(400, {"error": {"message": "redacted"}}), "provider_error"),
    (quota_error(quota_id="RequestsPerDay", delay="1s"), "quota_exhausted"),
    (quota_error(delay="22969s"), "rate_limit"),
    (quota_error(), "rate_limit"),
    (RuntimeError("redacted"), "internal_error"),
])
def test_permanent_and_unknown_errors_are_never_retried(error, reason):
    invoker = Mock(side_effect=error)
    calls = policy(invoker)
    assert assess(calls) == (None, reason)
    invoker.assert_called_once()


def test_parse_failure_keeps_usage_and_is_not_retried():
    invoker = Mock(return_value=ModelResponse(
        invalid=True, usage={"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
    ))
    calls = policy(invoker)
    assert assess(calls) == (None, "validation")
    invoker.assert_called_once()
    assert calls.stages["Gastroenterology"]["attempts"][0]["usage"]["total_tokens"] == 11


def test_wrapped_certificate_verification_failure_is_not_retried():
    error = httpx.ConnectError("transport wrapper")
    error.__cause__ = SSLCertVerificationError("certificate fixture")
    invoker = Mock(side_effect=error)
    assert assess(policy(invoker)) == (None, "provider_error")
    invoker.assert_called_once()


@pytest.mark.parametrize("provider_reason, expected", [
    ("FREE_TIER_VERIFICATION_REQUIRED", "FREE_TIER_VERIFICATION_REQUIRED"),
    ("API_KEY_IP_ADDRESS_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED"),
    ("SYNTHETIC_PRIVATE_SENTINEL", None),
    (["SYNTHETIC_PRIVATE_SENTINEL"], None),
])
def test_permission_denial_records_only_known_provider_reason(provider_reason, expected):
    error = ClientError(403, {"error": {
        "message": "SYNTHETIC_PRIVATE_SENTINEL",
        "details": [{
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": provider_reason,
            "metadata": {"fixture": "SYNTHETIC_PRIVATE_SENTINEL"},
        }],
    }})
    invoker = Mock(side_effect=error)
    calls = policy(invoker)
    assert assess(calls) == (None, "permission")
    invoker.assert_called_once()
    attempt = calls.stages["Gastroenterology"]["attempts"][0]
    assert attempt.get("provider_reason") == expected
    assert attempt["http_status"] == 403
    assert "SYNTHETIC_PRIVATE_SENTINEL" not in json.dumps(attempt)


@pytest.mark.integration
def test_pinned_sdk_transport_has_one_call_per_attempt_and_effective_timeout(caplog, monkeypatch):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://override.invalid")
    sentinels = "SYNTHETIC_TRANSPORT_PRIVATE_SENTINEL"
    body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(ASSESSMENT)}]},
                        "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 3,
                          "thoughtsTokenCount": 2, "totalTokenCount": 9},
        "modelVersion": "gemini-fixture-provider-revision",
    }
    client = GeminiTransport(Settings(planner_model="gemini-sdk-fixture", api_key="offline-placeholder").api_key)
    calls = policy(client, budget=2.5)
    observed_timeouts = []

    def mock_http(sdk, request, stream=False):
        assert urlsplit(request.url).hostname == "generativelanguage.googleapis.com"
        assert sdk._http_options.client_args["follow_redirects"] is False
        logging.getLogger("langchain_google_genai.chat_models").warning(sentinels)
        logging.getLogger("google_genai._api_client").warning(sentinels)
        observed_timeouts.append(request.timeout)
        if len(observed_timeouts) == 1:
            raise ServerError(503, {"error": {"message": sentinels}})
        return _api_client.HttpResponse({}, [json.dumps(body)])

    try:
        with patch.object(_api_client.BaseApiClient, "_request_once", autospec=True, side_effect=mock_http):
            output, reason = assess(calls)
    finally:
        client.close()

    assert reason is None and output.specialist == "Gastroenterology"
    assert observed_timeouts == [2.5, 2.0]
    assert calls.stages["Gastroenterology"]["attempt_count"] == len(observed_timeouts)
    failed_attempt, attempt = calls.stages["Gastroenterology"]["attempts"]
    assert failed_attempt["http_status"] == 503
    assert "transport_reason" not in failed_attempt
    assert attempt["usage"]["total_tokens"] == 9
    assert attempt["usage"]["output_tokens"] == 5
    assert attempt["usage"]["reasoning_tokens"] == 2
    assert attempt["model_revision"] == "gemini-fixture-provider-revision"
    assert attempt["specialist_alias_normalized"] is True
    assert sentinels not in caplog.text
    logging.getLogger("google_genai._api_client").warning("Unrelated logging still works")
    assert "Unrelated logging still works" in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize("model", ["gemini-policy-fixture", PILOT_MODEL])
def test_pinned_sdk_accepts_typed_planner_schema_and_model_sampling_defaults(model):
    payload = {
        "case_summary": "Mock summary", "complexity": "LOW",
        "selected_specialists": ["Pulmonology"],
        "specialist_tasks": [{"specialist": "Pulmonologist", "tasks": ["Mock task"]}],
        "routing_rationale": "Mock rationale", "requires_multi_specialist": False,
    }
    body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(payload)}]},
                        "finishReason": "STOP"}],
        "usageMetadata": {"totalTokenCount": 8},
    }
    client = GeminiTransport(Settings(planner_model="gemini-sdk-fixture", api_key="offline-placeholder").api_key)
    calls = policy(client, model=model)
    try:
        with patch.object(_api_client.BaseApiClient, "_request_once", autospec=True,
                          return_value=_api_client.HttpResponse({}, [json.dumps(body)])) as transport:
            output, reason = calls.invoke("planner", "Mock prompt", "Static", RoutedPlannerOutput)
    finally:
        client.close()
    assert reason is None and output.tasks_for("Pulmonology") == ["Mock task"]
    request = transport.call_args.args[1]
    assert urlsplit(request.url).path.endswith(f"/models/{model}:generateContent")
    generation = request.data["generationConfig"]
    if model == PILOT_MODEL:
        assert "temperature" not in generation
    else:
        assert generation["temperature"] == 0.7
    assert "specialist_tasks" in generation["responseJsonSchema"]["required"]
    usage = calls.stages["planner"]["attempts"][0]["usage"]
    assert usage["total_tokens"] == 8
    assert usage["input_tokens"] is None and usage["output_tokens"] is None


@pytest.mark.integration
def test_pinned_sdk_truncated_output_is_rejected_even_when_parseable():
    body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(ASSESSMENT)}]},
                        "finishReason": "MAX_TOKENS"}],
        "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 3, "totalTokenCount": 7},
    }
    client = GeminiTransport(Settings(planner_model="gemini-sdk-fixture", api_key="offline-placeholder").api_key)
    calls = policy(client)
    try:
        with patch.object(_api_client.BaseApiClient, "_request_once", autospec=True,
                          return_value=_api_client.HttpResponse({}, [json.dumps(body)])) as transport:
            assert assess(calls) == (None, "validation")
    finally:
        client.close()
    transport.assert_called_once()
    attempt = calls.stages["Gastroenterology"]["attempts"][0]
    assert attempt["finish_reason"] == "MAX_TOKENS"
    assert attempt["usage"]["total_tokens"] == 7


@pytest.mark.integration
@pytest.mark.parametrize("text", [
    json.dumps(ASSESSMENT)[:-1],
    '{"specialist":"Unknown",' + json.dumps(ASSESSMENT)[1:],
])
def test_pinned_sdk_rejects_malformed_or_ambiguous_json_with_stop(text):
    body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]},
                        "finishReason": "STOP"}],
    }
    client = GeminiTransport(Settings(planner_model="gemini-sdk-fixture", api_key="offline-placeholder").api_key)
    try:
        with patch.object(_api_client.BaseApiClient, "_request_once", autospec=True,
                          return_value=_api_client.HttpResponse({}, [json.dumps(body)])) as transport:
            assert assess(policy(client)) == (None, "validation")
    finally:
        client.close()
    transport.assert_called_once()
