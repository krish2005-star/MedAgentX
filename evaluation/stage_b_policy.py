"""Exact-fixture authorization and outbound contract for the paired pilot."""

import json
from hashlib import sha256
from random import Random
from time import time

from pydantic import BaseModel, ConfigDict, PositiveInt

from app.gemini import GEMINI_API_ORIGIN, InvocationStopped, classify_error, sdk_versions
from app.main import load_sample_cases
from evaluation.phase9 import canonical, digest
from evaluation.pilot_quota import MAX_RPM, PILOT_MODEL, quota_snapshot

CASE_IDS = ("case_001", "case_002", "case_003")
ARMS = ("B1", "B8")
CEILINGS = {"B1": 3, "B8": 27}
MAX_REQUESTS = 90
SEED = 321118


class StopPilot(InvocationStopped):
    """Fixed reason code suitable for storage without provider or case text."""


def strict_json(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise StopPilot("duplicate_json_field")
        return result

    def invalid(_):
        raise StopPilot("invalid_json_number")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def bundled_payload():
    bundled = {row["id"]: row["patient_case"] for row in load_sample_cases()}
    rows = [{"id": key, "family_id": f"bundled-development-{i:03}", "patient_case": bundled[key]}
            for i, key in enumerate(CASE_IDS, 1)]
    return rows, "".join(canonical(row) + "\n" for row in rows).encode("utf-8")


def schedule_for(rows):
    cases = Random(SEED).sample(rows, len(rows))
    schedule = [(arm, row) for row in cases for arm in ARMS]
    Random(SEED).shuffle(schedule)
    return schedule


def file_digest(raw):
    return sha256(raw.encode("utf-8") if isinstance(raw, str) else raw).hexdigest()


class Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class Limits(Closed):
    request_input: PositiveInt
    request_output: PositiveInt
    workflow_input: PositiveInt
    workflow_output: PositiveInt
    experiment_tokens: PositiveInt
    input_tpm: PositiveInt
    # Integer nanounits of approved currency; input charged at full uncached rate.
    input_rate_nanos: PositiveInt
    output_rate_nanos: PositiveInt
    spending_nanos: PositiveInt
    currency: str
    # Approved bound: wire bytes times multiplier, plus provider-side hidden overhead.
    tokens_per_wire_byte_upper: PositiveInt
    hidden_input_tokens_upper: PositiveInt


class Binding(Closed):
    arm: str
    stage: str
    template: str
    schema_sha256: str


class Approval(Closed):
    kind: str
    model: str
    origin: str
    protocol_sha256: str
    source_sha256: str
    assets: dict[str, str]
    sdk_versions: dict[str, str]
    dataset_sha256: str
    case_hashes: dict[str, str]
    schedule: list[list[str]]
    prompt_bindings: list[Binding]
    quota: dict
    rpm: PositiveInt
    limits: Limits
    verified_at_epoch: PositiveInt
    rights_review: str
    pricing_review: str
    provider_bounds_review: str
    other_traffic_paused: bool
    approved_revisions: list[str]


def validate_approval(data, payload, manifest, *, now=None):
    approval = Approval.model_validate(data)
    rows, expected = bundled_payload()
    if payload != expected:
        # No parsed caller content is used in the workflow.
        raise StopPilot("unapproved_case_payload")
    schedule = schedule_for(rows)
    if (approval.kind != "stage-b-v1" or approval.model != PILOT_MODEL or approval.origin != GEMINI_API_ORIGIN
            or approval.sdk_versions != sdk_versions()):
        raise StopPilot("unapproved_execution")
    if (approval.protocol_sha256 != manifest["protocol_sha256"]
            or approval.source_sha256 != digest(manifest["source_sha256"])
            or approval.assets != manifest["inputs_sha256"]):
        raise StopPilot("fingerprint_mismatch")
    if (approval.dataset_sha256 != file_digest(expected)
            or approval.case_hashes != {row["id"]: file_digest(row["patient_case"].encode()) for row in rows}
            or approval.schedule != [[arm, row["id"]] for arm, row in schedule]):
        raise StopPilot("schedule_or_dataset_mismatch")
    if (not approval.prompt_bindings or not approval.approved_revisions
            or not all(binding.stage and all(len(value) == 64 and set(value) <= set("0123456789abcdef")
                                             for value in (binding.template, binding.schema_sha256))
                       for binding in approval.prompt_bindings)
            or not all(approval.approved_revisions)):
        raise StopPilot("missing_prompt_or_revision_approval")
    if (not all(value.strip() for value in (approval.rights_review, approval.pricing_review,
                                           approval.provider_bounds_review, approval.limits.currency))
            or not approval.other_traffic_paused
            or not 0 <= (time() if now is None else now) - approval.verified_at_epoch <= 900
            or approval.rpm > MAX_RPM
            or approval.quota != quota_snapshot(approval.quota.get("project_requests_used"), MAX_REQUESTS)):
        raise StopPilot("invalid_or_stale_project_confirmation")
    return approval, schedule


def request_schema(request):
    return request.schema.model_json_schema()


def authorize_request(approval, request, job):
    if (request.model != approval.model or request.scope != job
            or not 0 < request.timeout <= 60 or request.wire_guard is not None
            or request.max_output_tokens is not None
            or request.temperature != (None if request.stage == "planner" else 0.0)):
        raise StopPilot("unapproved_request")
    schema = request_schema(request)
    # Match ModelCalls' schema digest, including its default ASCII escaping.
    schema_hash = file_digest(json.dumps(schema, sort_keys=True, separators=(",", ":")))
    arm = next((arm for arm, case_id in approval.schedule if digest([arm, case_id]) == job), None)
    binding = (arm, request.stage, request.template_sha256, schema_hash)
    if binding not in {(item.arm, item.stage, item.template, item.schema_sha256) for item in approval.prompt_bindings}:
        raise StopPilot("unapproved_prompt_or_schema")
    limits = approval.limits
    # Include an envelope allowance for SDK wrapping. The exact serialized wire size
    # is checked against this allowance at the HTTP transport before the send.
    size = len(json.dumps(request.prompt, ensure_ascii=True).encode()) + len(canonical(schema).encode()) + 4096
    tokens = size * limits.tokens_per_wire_byte_upper + limits.hidden_input_tokens_upper
    if tokens > limits.request_input:
        raise StopPilot("request_input_budget")
    return tokens, limits.request_output


def wire_check(http_request, model_request, input_reserved, output_reserved, limits):
    url = http_request.url
    if (http_request.method != "POST" or url.scheme != "https" or url.host != "generativelanguage.googleapis.com"
            or url.port not in (None, 443) or url.query or url.username or url.password
            or url.path != f"/v1beta/models/{model_request.model}:generateContent"):
        raise StopPilot("unexpected_network_request")
    if len(http_request.content) * limits.tokens_per_wire_byte_upper + limits.hidden_input_tokens_upper > input_reserved:
        raise StopPilot("wire_input_budget")
    body = strict_json(http_request.content)
    if (not isinstance(body, dict) or set(body) != {"contents", "generationConfig", "safetySettings"}
            or body["safetySettings"] != []
            or body["contents"] != [{"role": "user", "parts": [{"text": model_request.prompt}]}]):
        raise StopPilot("unexpected_outbound_fields")
    generation = body["generationConfig"]
    allowed = {"maxOutputTokens", "responseMimeType", "responseJsonSchema", "temperature", "candidateCount"}
    if (not isinstance(generation, dict) or generation.keys() - allowed
            or generation.get("maxOutputTokens") != output_reserved
            or generation.get("responseMimeType") != "application/json"
            or generation.get("responseJsonSchema") != request_schema(model_request)
            or ("temperature" in generation and generation["temperature"] != model_request.temperature)
            or generation.get("candidateCount", 1) != 1):
        raise StopPilot("unexpected_generation_fields")


def transient_rejection(error):
    # Only a provider-declared retryable rate rejection proves the request was rejected
    # before generation. Ambiguous timeouts and infrastructure failures are retained.
    failure = classify_error(error)
    return failure.http_status == 429 and failure.retryable
