import hashlib
import json
import logging
import math
import re
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from random import uniform
from ssl import SSLCertVerificationError
from time import monotonic, sleep
from typing import Any, Callable, TypeVar

import httpx
from google.genai.errors import APIError
from langchain_core.exceptions import OutputParserException
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import tracing_context
from pydantic import BaseModel, SecretStr, ValidationError

from .config import MODEL_ID_PATTERN, Settings
from .schemas import SpecialistOutput
from .local_policy import qualification_reserve, reserve_seconds, stage_limits

Output = TypeVar("Output", bound=BaseModel)
MAX_BACKOFF_SECONDS = 5
GEMINI_API_ORIGIN = "https://generativelanguage.googleapis.com"
FIXED_SAMPLING_MODELS = {"gemini-3.5-flash-lite", "gemini-3.6-flash"}
QUIET_PROVIDER = ContextVar("quiet_medagentx_provider", default=False)
FINISH_REASONS = {"STOP", "MAX_TOKENS", "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}


def _uses_fixed_sampling(model: str) -> bool:
    return re.sub(r"-\d{3}$", "", model.lower().rsplit("/", 1)[-1]) in FIXED_SAMPLING_MODELS


class _ProviderLogFilter(logging.Filter):
    def filter(self, record):
        return not QUIET_PROVIDER.get()


_PROVIDER_FILTER = _ProviderLogFilter()
_PROVIDER_LOGGERS = (
    "langchain_google_genai.chat_models",
    "langchain_google_genai._common",
    "google_genai.models",
    "google_genai._api_client",
    "httpx",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "google.auth._default",
)


@dataclass(frozen=True)
class ModelRequest:
    stage: str
    model: str
    temperature: float | None
    schema: type[BaseModel]
    timeout: float
    prompt: str = field(repr=False)
    template_sha256: str | None = None
    scope: str | None = None
    max_output_tokens: int | None = None
    wire_guard: Callable | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ModelResponse:
    payload: Any = field(default=None, repr=False)
    usage: dict | None = None
    revision: str | None = None
    invalid: bool = False
    finish_reason: str | None = None


Invoker = Callable[[ModelRequest], ModelResponse]


class InvocationStopped(RuntimeError):
    """A supervising request policy has latched a workflow stop."""


class LocalModelError(RuntimeError):
    """A sanitized failure from the isolated local runtime."""


@dataclass(frozen=True)
class Failure:
    code: str
    retryable: bool = False
    retry_after: float = 0
    provider_reason: str | None = None
    http_status: int | None = None
    transport_reason: str | None = None


ERROR_MESSAGES = {
    "invalid_input": "Patient case must be a nonblank string.",
    "configuration": "Gemini configuration is incomplete or invalid.",
    "authentication": "Gemini rejected the API credential.",
    "permission": "Gemini denied access to the requested resource.",
    "quota_exhausted": "Gemini quota is exhausted.",
    "rate_limit": "Gemini rate limit prevented completion.",
    "timeout": "Gemini request timed out.",
    "deadline": "Workflow scheduling budget expired.",
    "transient_provider": "Gemini is temporarily unavailable.",
    "provider_error": "Gemini rejected or could not complete the request.",
    "validation": "Model output did not match the required schema or role.",
    "internal_error": "Agent execution failed unexpectedly.",
    "local_upstream_unavailable": "The local worker stopped during an earlier stage.",
    "local_runtime": "The local model worker is unavailable.",
    "local_integrity": "A local model integrity or accounting check failed.",
    "local_busy": "A local model worker is already running.",
    "local_memory": "The local model memory requirement was not met.",
    "local_isolation": "The local model network isolation requirement was not met.",
    "local_timeout": "The local model request timed out and the worker was stopped.",
    "local_cancelled": "The local model assessment was cancelled.",
    "local_context": "The local model input exceeds its context allowance.",
    "local_budget": "The local generation workflow budget was exhausted.",
}


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON member.")
    return result


def _reject_json_constant(_: str) -> None:
    raise ValueError("Invalid JSON constant.")


class GeminiTransport:
    def __init__(self, api_key: SecretStr, *, guarded=False):
        self.api_key = api_key
        self.clients = {}
        self.guarded = guarded
        self.wire_guard = ContextVar("gemini_request_guard", default=None)

    def _check_wire(self, request):
        guard = self.wire_guard.get()
        if guard is None:
            raise RuntimeError("Guarded Gemini request lacks a reservation.")
        guard(request)

    def __call__(self, request: ModelRequest) -> ModelResponse:
        for name in _PROVIDER_LOGGERS:
            logging.getLogger(name).addFilter(_PROVIDER_FILTER)
        quiet = QUIET_PROVIDER.set(True)
        binding = self.wire_guard.set(request.wire_guard)
        try:
            if self.guarded and (request.wire_guard is None or request.max_output_tokens is None):
                raise RuntimeError("Guarded Gemini request lacks an approved budget.")
            with tracing_context(enabled=False):
                return self._invoke(request)
        finally:
            self.wire_guard.reset(binding)
            QUIET_PROVIDER.reset(quiet)

    def close(self) -> None:
        quiet = QUIET_PROVIDER.set(True)
        try:
            for chat in self.clients.values():
                with suppress(Exception):
                    chat.client.close()
        finally:
            QUIET_PROVIDER.reset(quiet)

    def _invoke(self, request: ModelRequest) -> ModelResponse:
        temperature = None if _uses_fixed_sampling(request.model) else request.temperature
        key = (request.model, temperature)
        if key not in self.clients:
            generation = {} if temperature is None else {"temperature": temperature}
            client_args = {"follow_redirects": False}
            if self.guarded:
                client_args.update(trust_env=False, event_hooks={"request": [self._check_wire]})
            self.clients[key] = ChatGoogleGenerativeAI(
                model=request.model,
                api_key=self.api_key,
                vertexai=False,
                base_url=GEMINI_API_ORIGIN,
                client_args=client_args,
                max_retries=1,
                cache=False,
                verbose=False,
                **generation,
            )
        client = self.clients[key].model_copy(update={"timeout": request.timeout})
        limits = {} if request.max_output_tokens is None else {"max_output_tokens": request.max_output_tokens}
        raw = client.invoke(
            request.prompt,
            response_mime_type="application/json",
            response_json_schema=request.schema.model_json_schema(),
            **limits,
        )
        try:
            payload = json.loads(
                raw.text, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant,
            )
        except ValueError:
            payload = None
        return ModelResponse(
            payload=payload,
            usage=raw.usage_metadata,
            revision=raw.response_metadata.get("model_name"),
            invalid=payload is None,
            finish_reason=raw.response_metadata.get("finish_reason"),
        )


def _quota_failure(error: APIError) -> Failure:
    body = error.details if isinstance(error.details, dict) else {}
    details = body.get("error", body)
    details = details.get("details", []) if isinstance(details, dict) else []
    if not isinstance(details, list):
        return Failure("rate_limit")
    retry_after = None
    short_window = False
    for detail in details:
        if not isinstance(detail, dict):
            continue
        detail_type = detail.get("@type")
        if detail_type == "type.googleapis.com/google.rpc.QuotaFailure":
            violations = detail.get("violations")
            if not isinstance(violations, list):
                continue
            for violation in violations:
                if not isinstance(violation, dict):
                    continue
                quota_id = re.sub(r"[^a-z]", "", str(violation.get("quotaId", "")).lower())
                if any(period in quota_id for period in ("perday", "permonth", "daily", "monthly")):
                    return Failure("quota_exhausted")
                if violation.get("quotaValue") in (0, "0"):
                    return Failure("quota_exhausted")
                short_window |= any(period in quota_id for period in ("perminute", "persecond"))
        if detail_type == "type.googleapis.com/google.rpc.RetryInfo":
            delay = detail.get("retryDelay")
            if isinstance(delay, str) and re.fullmatch(r"[0-9]{1,5}(?:\.[0-9]{1,9})?s", delay):
                retry_after = float(delay[:-1])
    if retry_after is not None and retry_after <= MAX_BACKOFF_SECONDS:
        return Failure("rate_limit", True, retry_after)
    return Failure("rate_limit", short_window and retry_after is None)


_PERMISSION_REASONS = {
    "API_KEY_HTTP_REFERRER_BLOCKED",
    "API_KEY_IP_ADDRESS_BLOCKED",
    "API_KEY_SERVICE_BLOCKED",
    "BILLING_DISABLED",
    "FREE_TIER_VERIFICATION_REQUIRED",
    "SERVICE_DISABLED",
}


def _permission_reason(error: APIError) -> str | None:
    body = error.details
    if not isinstance(body, dict):
        return None
    body = body.get("error", body)
    details = body.get("details") if isinstance(body, dict) else None
    if not isinstance(details, list):
        return None
    for item in details:
        if isinstance(item, dict) and item.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo":
            reason = item.get("reason")
            if isinstance(reason, str) and reason in _PERMISSION_REASONS:
                return reason
    return None


def _classify_api_error(error: APIError) -> Failure:
    status = error.code
    if status == 429:
        return replace(_quota_failure(error), http_status=429)
    if status == 401:
        return Failure("authentication", http_status=401)
    if status == 403:
        return Failure("permission", provider_reason=_permission_reason(error), http_status=403)
    if status in (408, 504):
        return Failure("timeout", True, http_status=status)
    if status in (500, 502, 503):
        return Failure("transient_provider", True, http_status=status)
    return Failure("provider_error", http_status=status if type(status) is int and 100 <= status <= 599 else None)


def classify_error(error: Exception) -> Failure:
    if isinstance(error, LocalModelError) and str(error).startswith("local_") and str(error) in ERROR_MESSAGES:
        return Failure(str(error))
    current = error
    transport_failure = None
    for _ in range(6):
        if isinstance(current, APIError):
            return _classify_api_error(current)
        if isinstance(current, SSLCertVerificationError):
            return Failure("provider_error", transport_reason="certificate_verification")
        if isinstance(current, (TimeoutError, httpx.TimeoutException)):
            transport_failure = Failure("timeout", True, transport_reason="network_timeout")
        elif transport_failure is None and isinstance(
            current, (ConnectionError, httpx.NetworkError, httpx.RemoteProtocolError),
        ):
            transport_failure = Failure("transient_provider", True, transport_reason="connection_or_protocol")
        if isinstance(current, (ValidationError, OutputParserException)):
            return Failure("validation")
        if not isinstance(current.__cause__, Exception):
            break
        current = current.__cause__
    return transport_failure or Failure("internal_error")


def _private_validation_diagnostic(error, schema=None):
    """Return bounded field paths and stable categories; never preserve values/messages."""
    if isinstance(error, ValidationError):
        locations = []
        failure_category = "schema_validation"
        for detail in error.errors(include_input=False, include_context=False)[:32]:
            path = [part for part in detail.get("loc", ()) if type(part) in (str, int)]
            code = detail.get("type", "unknown")
            category = {
                "missing": "missing_field",
                "extra_forbidden": "extra_field",
                "literal_error": "enum_mismatch",
                "string_pattern_mismatch": "pattern_mismatch",
                "string_too_long": "length_limit",
                "too_long": "length_limit",
                "value_error": "contract_invariant",
            }.get(code, "schema_type_or_constraint")
            if code == "value_error" and getattr(schema, "__name__", None) in {
                "LocalEvidenceSpecialistOutput", "LocalStructuredSpecialistOutput"
            }:
                category = "differential_consistency_failure"
                failure_category = category
            locations.append({"location": path, "category": category})
        return failure_category, locations
    if isinstance(error, OutputParserException):
        message = str(error)
        if "response cites evidence absent from its context" in message:
            return "out_of_scope_evidence_reference", []
        if "identifies a different specialist" in message:
            return "specialist_identity_mismatch", []
        if "Compact specialist response could not be mapped" in message:
            return "compact_contract_mapping", []
        if "Structured response was invalid or incomplete" in message:
            return "invalid_or_incomplete_response", []
        return "output_parser_validation", []
    return "response_validation_failure", []


def _usage_counts(usage: dict | None) -> dict | None:
    if not isinstance(usage, dict):
        return None
    input_details = usage.get("input_token_details") or {}
    output_details = usage.get("output_token_details") or {}
    values = {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cached_input_tokens": input_details.get("cache_read") if isinstance(input_details, dict) else None,
        "reasoning_tokens": output_details.get("reasoning") if isinstance(output_details, dict) else None,
    }
    # The pinned adapter fills missing token counters with zeros.
    counts = {
        key: value if type(value) is int and value > 0 else None
        for key, value in values.items()
    }
    return counts if any(value is not None for value in counts.values()) else None


class ModelCalls:
    """Perform and account for bounded model calls within one workflow run."""

    def __init__(self, settings: Settings, invoker: Invoker, deadline: float, *, clock=monotonic, sleeper=sleep,
                 jitter=uniform, scope=None, strict_responses=False, local=False, optimize_local=False):
        self.settings = settings
        self.invoker = invoker
        self.deadline = deadline
        self.clock = clock
        self.sleeper = sleeper
        self.jitter = jitter
        self.scope = scope
        self.strict_responses = strict_responses
        self.local = local
        self.optimize_local = optimize_local
        self.worker_stopped = False
        self.stages = {}
        self.blocked_models = set()
        self.authentication_failed = False

    def skip(self, stage: str, reason: str) -> None:
        self.stages[stage] = {
            "status": "skipped", "reason": reason, "latency_seconds": None,
            "attempt_count": 0, "retry_count": 0, "attempts": [],
        }

    def invoke(
        self,
        stage: str,
        prompt: str,
        template: str,
        schema: type[Output],
        check: Callable[[Output], None] | None = None,
        *,
        attempt_limit: int | None = None,
        deadline: float | None = None,
    ) -> tuple[Output | None, str | None]:
        deadline = self.deadline if deadline is None else min(self.deadline, deadline)
        max_attempts = self.settings.max_attempts if attempt_limit is None else min(
            self.settings.max_attempts, attempt_limit,
        )
        request_timeout = self.settings.request_timeout
        if self.local:
            max_attempts = 1
        if self.optimize_local:
            if self.worker_stopped:
                self.skip(stage, "local_upstream_unavailable")
                return None, "local_upstream_unavailable"
            qualification = getattr(self.invoker, "qualification", False) is True
            reserve = qualification_reserve(stage) if qualification else reserve_seconds(stage)
            deadline = min(deadline, self.deadline - reserve)
            request_timeout = min(request_timeout, stage_limits(stage, qualification=qualification)[2])
        model = self.settings.model_for(stage)
        if self.authentication_failed:
            self.skip(stage, "authentication")
            return None, None
        if model in self.blocked_models:
            self.skip(stage, "quota_exhausted")
            return None, None
        if deadline <= self.clock():
            self.skip(stage, "deadline")
            return None, "deadline" if self.optimize_local else None

        started = self.clock()
        temperature = None if stage == "planner" else 0.0
        attempts = []
        schema_json = json.dumps(schema.model_json_schema(), sort_keys=True, separators=(",", ":"))
        record = {
            "model_id": model,
            "generation": {
                "temperature": temperature,
                "adapter_temperature": (
                    0.7 if self.local else None if _uses_fixed_sampling(model) else
                    ChatGoogleGenerativeAI.model_fields["temperature"].default
                    if temperature is None else temperature
                ),
                "structured_output": "json_schema",
            },
            "prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(schema_json.encode()).hexdigest(),
            "attempts": attempts,
        }
        self.stages[stage] = record
        output = None
        reason = "deadline"
        for index in range(max_attempts):
            remaining = deadline - self.clock()
            if remaining <= 0:
                break
            # The integration truncates timeout to integer milliseconds.
            timeout = math.floor(min(request_timeout, remaining) * 1000) / 1000
            if timeout <= 0:
                break
            request = ModelRequest(stage, model, temperature, schema, timeout, prompt,
                                   record["prompt_sha256"], self.scope)
            output, failure, attempt = self._attempt(request, schema, check)
            attempts.append(attempt)
            if failure is None:
                reason = None
                break
            reason = failure.code
            if self.optimize_local and reason in {"local_timeout", "local_runtime", "local_memory",
                                                  "local_cancelled", "local_integrity"}:
                self.worker_stopped = True
            if reason == "authentication":
                self.authentication_failed = True
            elif reason == "quota_exhausted":
                self.blocked_models.add(model)
            if not failure.retryable or index + 1 == max_attempts:
                break
            delay = max(failure.retry_after, self.jitter(0.5, 1.0) * 2 ** index)
            delay = min(delay, MAX_BACKOFF_SECONDS)
            if self.clock() + delay >= deadline:
                reason = "deadline"
                break
            attempt["backoff_seconds"] = delay
            self.sleeper(delay)

        status = "failed" if attempts else "skipped"
        if output is not None:
            status = "success"
        record.update(
            status=status,
            reason=reason,
            latency_seconds=self.clock() - started,
            attempt_count=len(attempts),
            retry_count=max(0, len(attempts) - 1),
        )
        return output, reason

    def _attempt(self, request, schema, check):
        started = self.clock()
        attempt = {
            "timeout_seconds": request.timeout, "usage": None,
            "model_revision": None, "finish_reason": None,
        }
        output = None
        failure = None
        returned = False
        try:
            response = self.invoker(request)
            returned = True
            if not isinstance(response, ModelResponse):
                raise OutputParserException("Unexpected model response envelope.")
            attempt["usage"] = _usage_counts(response.usage)
            candidate = response.revision
            if (
                isinstance(candidate, str)
                and re.fullmatch(MODEL_ID_PATTERN, candidate)
                and (bool(re.fullmatch(r"[a-f0-9]{40}", candidate)) if self.local
                     else candidate.removeprefix("models/").startswith("gemini-"))
                and (self.settings.api_key is None or candidate != self.settings.api_key.get_secret_value())
            ):
                attempt["model_revision"] = candidate
            finish = response.finish_reason
            if isinstance(finish, str) and finish in FINISH_REASONS:
                attempt["finish_reason"] = finish
            if response.invalid or finish not in (None, "STOP"):
                raise OutputParserException("Structured response was invalid or incomplete.")
            parsed = schema.model_validate(response.payload)
            if check is not None:
                check(parsed)
            if isinstance(parsed, SpecialistOutput) and isinstance(response.payload, dict):
                attempt["specialist_alias_normalized"] = response.payload["specialist"] != parsed.specialist
            output = parsed
        except InvocationStopped:
            raise
        except Exception as exc:
            failure = classify_error(exc)
            if self.local and hasattr(self.invoker, "record_validation_failure"):
                category, locations = _private_validation_diagnostic(exc, schema)
                self.invoker.record_validation_failure(
                    stage=request.stage,
                    schema=schema,
                    category=category,
                    locations=locations,
                )
            if self.strict_responses and failure.code == "validation":
                raise InvocationStopped("invalid_structured_response") from None
        if self.optimize_local:
            attempt.update(dispatched=getattr(self.invoker, "last_dispatch", None), response_returned=returned,
                           output_validated=output is not None)
        attempt["reason"] = failure.code if failure else None
        if failure is not None:
            for name in ("provider_reason", "http_status", "transport_reason"):
                value = getattr(failure, name)
                if value is not None:
                    attempt[name] = value
        attempt["latency_seconds"] = self.clock() - started
        return output, failure, attempt


def sdk_versions() -> dict[str, str]:
    return {package: version(package) for package in ("langchain-google-genai", "google-genai")}
