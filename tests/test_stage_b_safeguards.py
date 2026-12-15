import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import httpx
import pytest
from google.genai import _api_client
from google.genai.errors import ClientError
from pydantic import SecretStr, ValidationError

from app.gemini import GEMINI_API_ORIGIN, GeminiTransport, ModelRequest, ModelResponse
from app.prompts import PLANNER_PROMPT
from app.report.demo import _fixture
from app.schemas import RoutedPlannerOutput
from evaluation.live_pilot import Ledger, run, run_paired
from evaluation.phase9 import digest
from evaluation.pilot_quota import PILOT_MODEL, attach_quota
from evaluation.stage_b_policy import (
    StopPilot, authorize_request, file_digest, strict_json, validate_approval, wire_check,
)
from evaluation.stage_b_rehearsal import fake_clock, mock_approval, rehearse, simulated_wire


@pytest.fixture
def approval_data():
    return mock_approval()


@pytest.mark.parametrize("change", [
    "case_text", "case_id", "nested_reference", "arm", "order", "protocol_sha256",
    "source_sha256", "dataset_sha256", "assets", "model", "origin", "sdk_versions",
    "rights_review", "provider_bounds_review", "pricing_review", "other_traffic_paused",
    "verified_at_epoch", "prompt_bindings", "stale_quota",
])
def test_authorization_fail_closed(approval_data, change):
    data, payload, manifest = approval_data
    if change in {"case_text", "case_id", "nested_reference"}:
        rows = [json.loads(line) for line in payload.splitlines()]
        if change == "nested_reference":
            rows[0]["patient_case"] = {"observations": "synthetic", "evaluator": {"answer": "CANARY"}}
        elif change == "case_id":
            rows[0]["id"] = "not-approved"
        else:
            rows[0]["patient_case"] += " CANARY"
        payload = "\n".join(json.dumps(row) for row in rows).encode()
        data["dataset_sha256"] = file_digest(payload)
    elif change == "arm":
        data["schedule"][0][0] = "B2"
    elif change == "order":
        data["schedule"].reverse()
    elif change == "stale_quota":
        data["quota"]["date_pacific"] = "2001-01-01"
    else:
        data[change] = {
            "assets": {}, "other_traffic_paused": False, "verified_at_epoch": 1,
            "prompt_bindings": [], "sdk_versions": {},
        }.get(change, "")
    with pytest.raises((StopPilot, ValueError, ValidationError)):
        validate_approval(data, payload, manifest)


def test_strict_json_rejects_nested_duplicate_and_unexpected_approval_fields(approval_data):
    with pytest.raises(StopPilot, match="duplicate_json_field"):
        strict_json(b'{"case":{"id":"authorized","id":"unauthorized"}}')
    data, payload, manifest = approval_data
    data["limits"]["reference"] = {"answer": "CANARY"}
    with pytest.raises(ValidationError):
        validate_approval(data, payload, manifest)


def test_legacy_untagged_paired_or_connectivity_approval_cannot_bypass(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDAGENTX_LIVE_PILOT_AUTHORIZATION", "invalid-local-test-value")
    path = tmp_path / "approval.json"
    path.write_text('{"arms":["B1","B8"]}')
    with pytest.raises(RuntimeError, match="authorization is absent"):
        run(path, tmp_path / "cases.jsonl", tmp_path / "db")
    assert not (tmp_path / "db").exists()


def first_job(schedule):
    arm, case = schedule[0]
    assert arm == "B8"
    return digest([arm, case["id"]])


def planner(job, **changes):
    return replace(ModelRequest("planner", PILOT_MODEL, None, RoutedPlannerOutput, 60,
                                "Bundled synthetic observation", file_digest(PLANNER_PROMPT), job), **changes)


def open_ledger(tmp_path, approval, schedule, clock=None):
    db = sqlite3.connect(tmp_path / "checkpoint.sqlite")
    attach_quota(db, tmp_path / "quota.sqlite")
    ledger = Ledger(db, 90, 0, approval.quota, approval=approval, **(clock or fake_clock()))
    ledger.bind("fixture-approval", schedule)
    return ledger


def synthetic_response(request, *, usage=None):
    simulated_wire(request)
    return ModelResponse({}, usage=usage, revision="gemini-offline-fixture")


@pytest.mark.parametrize("field,reason", [
    ("request_input", "request_input_budget"), ("workflow_input", "workflow_token_budget"),
    ("workflow_output", "workflow_token_budget"), ("experiment_tokens", "experiment_token_budget"),
    ("spending_nanos", "spending_budget"), ("input_tpm", "project_input_tpm"),
])
def test_budget_stops_before_dispatch(approval_data, tmp_path, field, reason):
    data, payload, manifest = approval_data
    data["limits"][field] = 1
    approval, schedule = validate_approval(data, payload, manifest)
    ledger = open_ledger(tmp_path, approval, schedule)
    try:
        job = first_job(schedule)
        ledger.claim(job, 27)
        def unreachable(_):
            pytest.fail("blocked budget dispatched")
        with pytest.raises(StopPilot, match=reason):
            ledger.wrap(job, 27, unreachable)(planner(job))
        assert ledger.db.execute("SELECT count(*) FROM requests").fetchone() == (0,)
    finally:
        ledger.db.close()


@pytest.mark.parametrize("changes,reason", [
    ({"model": "gemini-unapproved"}, "unapproved_request"),
    ({"scope": "unapproved-scope"}, "unapproved_request"),
    ({"template_sha256": "a"*64}, "unapproved_prompt_or_schema"),
    ({"timeout": 300}, "unapproved_request"),
    ({"prompt": "x"*120_000}, "request_input_budget"),
])
def test_unapproved_logical_requests(approval_data, changes, reason):
    approval, schedule = validate_approval(*approval_data)
    job = first_job(schedule)
    with pytest.raises(StopPilot, match=reason):
        authorize_request(approval, planner(job, **changes), job)


@pytest.mark.parametrize("mutation,reason", [
    ("origin", "unexpected_network_request"), ("auxiliary", "unexpected_network_request"),
    ("reference", "unexpected_outbound_fields"), ("contents", "unexpected_outbound_fields"),
    ("output", "unexpected_generation_fields"), ("schema", "unexpected_generation_fields"),
])
def test_wire_contract(approval_data, mutation, reason):
    approval, schedule = validate_approval(*approval_data)
    job = first_job(schedule)
    request = planner(job)
    incoming, outgoing = authorize_request(approval, request, job)
    captured = []
    simulated_wire(replace(request, wire_guard=captured.append, max_output_tokens=outgoing))
    outgoing_request, = captured
    url = str(outgoing_request.url)
    body = json.loads(outgoing_request.content)
    if mutation == "origin":
        url = url.replace(GEMINI_API_ORIGIN, "https://example.invalid")
    if mutation == "auxiliary":
        url = url.replace("generateContent", "countTokens")
    if mutation == "reference":
        body["reference"] = {"expected_answer": "CANARY"}
    if mutation == "contents":
        body["contents"][0]["parts"].append({"text": "CANARY"})
    if mutation == "output":
        body["generationConfig"]["maxOutputTokens"] = outgoing + 1
    if mutation == "schema":
        body["generationConfig"]["responseJsonSchema"] = {}
    wire_check(outgoing_request, request, incoming, outgoing, approval.limits)
    with pytest.raises(StopPilot, match=reason):
        wire_check(httpx.Request("POST", url, json=body), request, incoming, outgoing, approval.limits)


def test_sdk_guarded_http_transport_matches_wire_contract(approval_data, monkeypatch):
    approval, schedule = validate_approval(*approval_data)
    request = planner(first_job(schedule))
    incoming, outgoing = authorize_request(approval, request, request.scope)
    received = []

    def handler(http_request):
        received.append(http_request)
        reply = _fixture(request, "full", ("Pulmonology",)).payload
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": json.dumps(reply)}], "role": "model"},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 7, "totalTokenCount": 12},
            "modelVersion": "gemini-offline-fixture",
        })

    monkeypatch.setattr(_api_client, "SyncHttpxClient",
                        lambda **kwargs: httpx.Client(transport=httpx.MockTransport(handler), **kwargs))
    transport = GeminiTransport(SecretStr("fixture-placeholder"), guarded=True)
    try:
        approved = replace(request, max_output_tokens=outgoing, wire_guard=lambda wire: wire_check(
            wire, request, incoming, outgoing, approval.limits
        ))
        result = transport(approved)
        assert result.revision == "gemini-offline-fixture"
        assert len(received) == 1
        with pytest.raises(RuntimeError, match="approved budget"):
            transport(request)
        assert len(received) == 1
    finally:
        transport.close()


@pytest.mark.parametrize("outcome,state,reason", [
    ("missing", "completed", None), ("actual", "completed", None),
    ("ambiguous", "uncertain", "uncertain_provider_outcome"),
    ("bypass", "reserved", "transport_bypassed_wire_guard"),
    ("wrong_revision", "completed", "unapproved_model_revision"),
    ("exceeds", "uncertain", "usage_exceeded_reservation"),
])
def test_request_accounting_and_ambiguous_outcomes(approval_data, tmp_path, outcome, state, reason):
    approval, schedule = validate_approval(*approval_data)
    ledger = open_ledger(tmp_path, approval, schedule)
    job = first_job(schedule)
    request = planner(job)
    reserved = authorize_request(approval, request, job)
    ledger.claim(job, 27)

    def provider(req):
        if outcome == "bypass":
            return ModelResponse({})
        simulated_wire(req)
        if outcome == "ambiguous":
            raise TimeoutError("provider body CANARY")
        usage = {"input_tokens": 12, "output_tokens": 7, "total_tokens": 19} if outcome != "missing" else None
        if outcome == "exceeds":
            usage["input_tokens"] = reserved[0] + 1
        model = "gemini-unapproved" if outcome == "wrong_revision" else "gemini-offline-fixture"
        return ModelResponse({}, usage=usage, revision=model)

    try:
        send = ledger.wrap(job, 27, provider)
        if reason:
            with pytest.raises(StopPilot, match=reason):
                send(request)
        else:
            send(request)
        actual_state, incoming, outgoing = ledger.db.execute(
            "SELECT status,input_tokens,output_tokens FROM request_usage"
        ).fetchone()
        assert actual_state == state
        assert (incoming, outgoing) == ((12, 7) if outcome in {"actual", "wrong_revision"} else reserved)
        with pytest.raises(RuntimeError, match="in-flight"):
            ledger.claim(job, 27)
    finally:
        ledger.db.close()


def test_retryable_explicit_rejection_is_accounted_and_latches_second(approval_data, tmp_path, monkeypatch):
    from evaluation import live_pilot
    approval, schedule = validate_approval(*approval_data)
    ledger = open_ledger(tmp_path, approval, schedule)
    job = first_job(schedule)
    ledger.claim(job, 27)
    monkeypatch.setattr(live_pilot, "transient_rejection", lambda error: isinstance(error, ClientError))

    def reject(request):
        simulated_wire(request)
        raise ClientError(429, {"error": {"message": "fixture rejection"}})

    try:
        send = ledger.wrap(job, 27, reject)
        with pytest.raises(ClientError):
            send(planner(job))
        with pytest.raises(StopPilot, match="repeated_provider_rejection"):
            send(planner(job))
        assert ledger.db.execute("SELECT status FROM request_usage ORDER BY request_id").fetchall() == [
            ("rejected",), ("rejected",)
        ]
    finally:
        ledger.db.close()


@pytest.mark.parametrize("boundary", ["reserved", "in_flight", "response_not_persisted", "report_not_persisted"])
def test_interrupted_checkpoint_requires_reconciliation(approval_data, tmp_path, boundary):
    approval, schedule = validate_approval(*approval_data)
    job = first_job(schedule)
    ledger = open_ledger(tmp_path, approval, schedule)
    ledger.claim(job, 27)
    request = planner(job)
    tokens = authorize_request(approval, request, job)
    _, request_id = ledger.reserve(job, "planner", 27, ledger.clock() + 60, tokens)
    if boundary != "reserved":
        ledger.transition(request_id, "reserved", "in_flight")
    if boundary == "report_not_persisted":
        ledger.transition(request_id, "in_flight", "completed")
    ledger.db.close()

    reopened = open_ledger(tmp_path, approval, schedule)
    try:
        with pytest.raises(RuntimeError, match="in-flight"):
            reopened.claim(job, 27)
        assert reopened.db.execute("SELECT count(*) FROM requests").fetchone() == (1,)
    finally:
        reopened.db.close()


def test_pending_checkpoint_can_resume_without_duplicate(approval_data, tmp_path):
    approval, schedule = validate_approval(*approval_data)
    ledger = open_ledger(tmp_path, approval, schedule)
    ledger.db.close()
    reopened = open_ledger(tmp_path, approval, schedule)
    try:
        assert reopened.claim(first_job(schedule), 27)
        assert reopened.db.execute("SELECT count(*) FROM requests").fetchone() == (0,)
    finally:
        reopened.db.close()


def test_concurrent_reservation_enforces_budget_at_transaction_boundary(approval_data, tmp_path):
    data, payload, manifest = approval_data
    approval, schedule = validate_approval(data, payload, manifest)
    job = first_job(schedule)
    parent = open_ledger(tmp_path, approval, schedule)
    parent.claim(job, 27)
    parent.db.close()
    barrier = Barrier(2)

    def race():
        ledger = open_ledger(tmp_path, approval, schedule)
        try:
            barrier.wait(timeout=10)
            return ledger.reserve(job, "planner", 1, ledger.clock() + 60, (100, 100))[1]
        except RuntimeError:
            return None
        finally:
            ledger.db.close()

    with ThreadPoolExecutor(2) as pool:
        assert sorted(value is None for value in pool.map(lambda _: race(), range(2))) == [False, True]


def test_invalid_response_stops_and_preserves_failed_job(approval_data, tmp_path):
    approval, schedule = validate_approval(*approval_data)
    checkpoint, quota = tmp_path / "checkpoint.sqlite", tmp_path / "quota.sqlite"
    calls = []
    def invalid(request):
        calls.append(request.stage)
        return synthetic_response(request)
    with pytest.raises(StopPilot, match="invalid_structured_response"):
        run_paired(approval, schedule, checkpoint, quota, invalid, ledger_options=fake_clock())
    with sqlite3.connect(checkpoint) as db:
        assert db.execute("SELECT count(*) FROM jobs WHERE status='stopped'").fetchone() == (1,)
        assert "invalid_structured_response" in db.execute("SELECT payload FROM jobs WHERE status='stopped'").fetchone()[0]
    with pytest.raises(RuntimeError, match="in-flight"):
        run_paired(approval, schedule, checkpoint, quota, invalid, ledger_options=fake_clock())
    assert calls == ["planner"]


def test_corrupt_checkpoint_never_dispatches(approval_data, tmp_path):
    approval, schedule = validate_approval(*approval_data)
    checkpoint, quota = tmp_path / "checkpoint.sqlite", tmp_path / "quota.sqlite"
    checkpoint.write_bytes(b"not sqlite")
    checkpoint.chmod(0o600)
    with pytest.raises((StopPilot, sqlite3.DatabaseError)):
        run_paired(approval, schedule, checkpoint, quota, lambda _: pytest.fail("corrupt checkpoint dispatched"))


def test_exact_six_workflow_rehearsal():
    result = rehearse()
    assert result["workflow_count"] == 6
    assert result["provider_requests"] == result["unexpected_network_attempts"] == 0
    assert result["request_states"] == {"completed": result["mock_attempts"]}
    assert result["mock_budget_debits"]["input_tokens"] == 20 * result["mock_attempts"]
    assert result["mock_budget_debits"]["output_tokens"] == 10 * result["mock_attempts"]
    assert result["checkpoint_replay_additional_requests"] == 0
    for row in result["workflows"]:
        expected = ("text", {"text"}) if row["arm"] == "B1" else ("hybrid", {"text", "graph"})
        assert (row["retrieval_mode"], set(row["artifacts"])) == expected
        assert row["report_validation_status"] == "passed"
    assert {"planner", "consensus", "critic_answer", "critic_compare", "critic_refine_1",
            "critic_recheck_1"} <= result["stages"].keys()


def test_invalid_payload_never_reaches_transport_or_checkpoint(approval_data, tmp_path):
    data, payload, manifest = approval_data
    poisoned = payload.replace(b'"family_id":', b'"reference":{"answer":"PRIVATE_CANARY"},"family_id":', 1)
    with pytest.raises(StopPilot, match="unapproved_case_payload") as error:
        validate_approval(data, poisoned, manifest)
    assert "PRIVATE_CANARY" not in str(error.value)
    assert not list(tmp_path.iterdir())


def test_guarded_run_stops_before_reserving_unapproved_evidence(approval_data, tmp_path, monkeypatch):
    from evaluation import live_pilot
    approval, schedule = validate_approval(*approval_data)
    invalid = tmp_path / "development-v1.json"
    invalid.write_text('{"content":"PRIVATE_CANARY"}')
    monkeypatch.setattr(live_pilot, "DEFAULT_CORPUS", invalid)

    def blocked(_):
        pytest.fail("unapproved evidence reached transport")

    checkpoint, quota = tmp_path / "checkpoint.sqlite", tmp_path / "quota.sqlite"
    with pytest.raises(StopPilot, match="unapproved_evidence"):
        run_paired(approval, schedule, checkpoint, quota, blocked)
    with sqlite3.connect(checkpoint) as db:
        assert db.execute("SELECT count(*) FROM requests").fetchone() == (0,)


def test_checkpoint_commit_failure_preserves_in_flight_reservation(approval_data, tmp_path):
    approval, schedule = validate_approval(*approval_data)
    ledger = open_ledger(tmp_path, approval, schedule)
    job = first_job(schedule)
    ledger.claim(job, 27)
    ledger.db.executescript("""
        CREATE TRIGGER fail_completion BEFORE UPDATE ON request_usage
        WHEN NEW.status='completed' BEGIN SELECT RAISE(ABORT,'fixture write failure'); END;
    """)
    with pytest.raises(sqlite3.IntegrityError):
        ledger.wrap(job, 27, synthetic_response)(planner(job))
    assert ledger.db.execute("SELECT status FROM request_usage").fetchone() == ("in_flight",)
    ledger.db.close()
    reopened = open_ledger(tmp_path, approval, schedule)
    try:
        with pytest.raises(RuntimeError, match="in-flight"):
            reopened.claim(job, 27)
        assert reopened.db.execute("SELECT count(*) FROM requests").fetchone() == (1,)
    finally:
        reopened.db.close()


def test_unknown_legacy_tpm_reservation_blocks_wire(approval_data, tmp_path):
    approval, schedule = validate_approval(*approval_data)
    ledger = open_ledger(tmp_path, approval, schedule)
    job = first_job(schedule)
    ledger.claim(job, 27)
    try:
        with ledger.db:
            ledger.db.execute("INSERT INTO quota.reservations(date_pacific,reserved_at) VALUES (?,?)",
                              (approval.quota["date_pacific"], ledger.wall_clock() - 5))
        with pytest.raises(StopPilot, match="project_input_tpm"):
            ledger.wrap(job, 27, synthetic_response)(planner(job))
        assert ledger.db.execute("SELECT status FROM request_usage").fetchone() == ("rejected",)
    finally:
        ledger.db.close()


def test_quota_exhaustion_blocks_remaining_job(approval_data, tmp_path):
    approval, schedule = validate_approval(*approval_data)
    ledger = open_ledger(tmp_path, approval, schedule)
    try:
        with ledger.db:
            ledger.db.executemany("INSERT INTO quota.reservations(date_pacific,reserved_at) VALUES (?,?)",
                                  [(approval.quota["date_pacific"], ledger.wall_clock() - 61)] * 400)
        with pytest.raises(RuntimeError, match="job_quota_headroom"):
            ledger.claim(first_job(schedule), 27)
        assert ledger.db.execute("SELECT count(*) FROM requests").fetchone() == (0,)
    finally:
        ledger.db.close()
