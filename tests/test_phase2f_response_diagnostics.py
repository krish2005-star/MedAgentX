import json
import os
from contextlib import nullcontext
from hashlib import sha256
from time import monotonic

import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from app import local_llm
from app.gemini import LocalModelError, ModelCalls, ModelResponse, _private_validation_diagnostic
from app.config import Settings
from app.schemas import LocalEvidenceSpecialistOutput
from app.specialists._shared import validate_assessment


ROLE = "Neurology"
EVIDENCE_ID = "ev-" + "a" * 24


def valid_response(**changes):
    payload = {
        "specialist": ROLE,
        "assessment": "The available information is limited.",
        "possible_conditions": [],
        "supporting_findings": [],
        "missing_information": ["A focused neurological examination is unavailable."],
        "risk_level": "UNCERTAIN",
        "rationale": "There is not enough information for a defensible possibility.",
        "limitations": ["No examination findings were supplied."],
        "evidence_supported_conditions": [],
        "evidence_supported_findings": [],
        "differential_status": "insufficient",
    }
    return {**payload, **changes}


@pytest.mark.parametrize("changes,location", [
    ({"assessment": None}, "assessment"),
    ({"unexpected": "extra"}, "unexpected"),
    ({"differential_status": "certain"}, "differential_status"),
])
def test_dcustom_schema_rejects_missing_extra_and_invalid_status(changes, location):
    with pytest.raises(ValidationError) as error:
        LocalEvidenceSpecialistOutput.model_validate(valid_response(**changes))
    assert location in str(error.value)


@pytest.mark.parametrize("changes", [
    {"differential_status": "insufficient", "possible_conditions": ["Migraine"]},
    {"differential_status": "evidence_supported", "possible_conditions": ["Migraine"]},
    {"differential_status": "tentative"},
    {"differential_status": "tentative", "possible_conditions": ["Migraine"],
     "evidence_supported_conditions": [{"statement": "A different condition", "evidence_ids": [EVIDENCE_ID]}]},
])
def test_differential_invariants_reject_contradictory_or_unsupported_fields(changes):
    with pytest.raises(ValidationError):
        LocalEvidenceSpecialistOutput.model_validate(valid_response(**changes))


def test_validation_diagnostics_distinguish_schema_and_differential_failures():
    try:
        LocalEvidenceSpecialistOutput.model_validate(valid_response(assessment=None))
    except ValidationError as error:
        category, locations = _private_validation_diagnostic(error, LocalEvidenceSpecialistOutput)
    assert category == "schema_validation"
    assert any(row["location"] == ["assessment"] for row in locations)

    try:
        LocalEvidenceSpecialistOutput.model_validate(valid_response(
            differential_status="insufficient", possible_conditions=["Migraine"]))
    except ValidationError as error:
        category, locations = _private_validation_diagnostic(error, LocalEvidenceSpecialistOutput)
    assert category == "differential_consistency_failure"
    assert locations and locations[0]["category"] == "differential_consistency_failure"


@pytest.mark.parametrize(("message", "expected"), [
    ("The response identifies a different specialist.", "specialist_identity_mismatch"),
    ("The response cites evidence absent from its context.", "out_of_scope_evidence_reference"),
])
def test_validation_diagnostics_distinguish_identity_and_scope(message, expected):
    category, locations = _private_validation_diagnostic(OutputParserException(message))
    assert category == expected and locations == []


def test_valid_abstention_is_preserved_without_fabricated_differential():
    result = LocalEvidenceSpecialistOutput.model_validate(valid_response())
    assert result.differential_status == "insufficient"
    assert result.possible_conditions == []
    assert result.missing_information


def test_valid_supported_possibility_requires_and_preserves_scoped_reference():
    payload = valid_response(
        differential_status="evidence_supported",
        possible_conditions=["Migraine"],
        evidence_supported_conditions=[{"statement": "Migraine", "evidence_ids": [EVIDENCE_ID]}],
        missing_information=[],
    )
    output = LocalEvidenceSpecialistOutput.model_validate(payload)
    validate_assessment(output, ROLE, {EVIDENCE_ID}, {"ev": {"citation_status": "available"}})
    assert output.possible_conditions == ["Migraine"]


def test_evidence_scope_rejects_unknown_citation_without_repair():
    payload = valid_response(
        differential_status="evidence_supported",
        possible_conditions=["Migraine"],
        evidence_supported_conditions=[{"statement": "Migraine", "evidence_ids": [EVIDENCE_ID]}],
        missing_information=[],
    )
    output = LocalEvidenceSpecialistOutput.model_validate(payload)
    with pytest.raises(OutputParserException, match="evidence absent"):
        validate_assessment(output, ROLE, set(), {"ev": {"citation_status": "available"}})


def test_native_specialist_schema_is_sent_as_json_schema_not_unconstrained(monkeypatch, tmp_path):
    diagnostics = local_llm.PrivateResponseDiagnostics(tmp_path / "private")
    runtime = local_llm.LocalRuntime(diagnostics=diagnostics)
    monkeypatch.setattr(runtime, "_deadline", lambda _: nullcontext(monotonic() + 60))
    monkeypatch.setattr(runtime, "_tokens", lambda *_: ([1, 2], "test"))
    captured = {}

    def completion(args, _deadline, cap):
        captured.update(args)
        payload = json.dumps(valid_response())
        return payload, {"stop_type": "eos", "tokens_evaluated": 2,
                         "tokens_predicted": len(payload.split()), "truncated": False}, monotonic()

    monkeypatch.setattr(runtime, "_completion", completion)
    response = runtime.generate("synthetic", LocalEvidenceSpecialistOutput, 1024, 60,
                                stage="Neurology")
    assert response.invalid is False
    assert captured["json_schema"] == LocalEvidenceSpecialistOutput.model_json_schema()
    assert "grammar" not in captured


@pytest.mark.parametrize("payload,terminal,expected_reason,expected_json", [
    ('{"assessment":', {"stop_type": "eos", "truncated": False}, "invalid_or_incomplete", "invalid_json"),
    ('{"assessment":"part', {"stop_type": "limit", "truncated": True}, "token_limit", "incomplete_or_invalid"),
])
def test_diagnostics_record_malformed_and_truncated_responses(
        monkeypatch, tmp_path, payload, terminal, expected_reason, expected_json):
    diagnostics = local_llm.PrivateResponseDiagnostics(tmp_path / "private", capture_raw=True)
    runtime = local_llm.LocalRuntime(diagnostics=diagnostics)
    monkeypatch.setattr(runtime, "_deadline", lambda _: nullcontext(monotonic() + 60))
    monkeypatch.setattr(runtime, "_tokens", lambda *_: ([1, 2], "test"))
    monkeypatch.setattr(runtime, "_completion", lambda *_: (
        payload, {**terminal, "tokens_evaluated": 2, "tokens_predicted": 5}, monotonic()))
    response = runtime.generate("synthetic", LocalEvidenceSpecialistOutput, 1024, 60,
                                stage="Neurology")
    assert response.invalid is True
    event = json.loads((diagnostics.directory / "dispatch-01.json").read_text())
    assert event["stage"] == "Neurology"
    assert event["schema_sha256"] == sha256(json.dumps(
        LocalEvidenceSpecialistOutput.model_json_schema(), sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    assert event["termination_reason"] == expected_reason
    assert event["json_state"] == expected_json
    assert (diagnostics.directory / "dispatch-01.raw").read_text() == payload
    assert os.stat(diagnostics.directory).st_mode & 0o777 == 0o700
    assert os.stat(diagnostics.directory / "dispatch-01.raw").st_mode & 0o777 == 0o600


def test_raw_capture_is_off_by_default_and_validation_path_is_private(tmp_path):
    diagnostics = local_llm.PrivateResponseDiagnostics(tmp_path / "private")
    dispatch = diagnostics.begin(stage="Neurology", schema_sha256="b" * 64, cap=1024)
    diagnostics.response(dispatch, raw="synthetic completion", termination="complete",
                         stop="eos", truncated=False, produced=3, json_state="valid_json")
    diagnostics.validation_failure(stage="Neurology", schema_sha256="b" * 64,
                                   category="schema_validation",
                                   locations=[{"location": ["assessment"], "category": "missing_field"}])
    event = json.loads((diagnostics.directory / "dispatch-01.json").read_text())
    validation = json.loads((diagnostics.directory / "dispatch-01.validation.json").read_text())
    assert event["response_length_characters"] == len("synthetic completion")
    assert event["raw_capture_enabled"] is False
    assert not (diagnostics.directory / "dispatch-01.raw").exists()
    assert validation["error_locations"] == [{"location": ["assessment"], "category": "missing_field"}]


def test_partial_native_stream_is_recorded_as_bounded_failure(monkeypatch, tmp_path):
    diagnostics = local_llm.PrivateResponseDiagnostics(tmp_path / "private", capture_raw=True,
                                                       max_response_bytes=8)
    runtime = local_llm.LocalRuntime(diagnostics=diagnostics)
    monkeypatch.setattr(runtime, "_deadline", lambda _: nullcontext(monotonic() + 60))
    monkeypatch.setattr(runtime, "_tokens", lambda *_: ([1, 2], "test"))

    def failed_completion(*_):
        runtime.last_partial_response = "partial synthetic completion"
        raise LocalModelError("local_runtime")

    monkeypatch.setattr(runtime, "_completion", failed_completion)
    with pytest.raises(LocalModelError, match="local_runtime"):
        runtime.generate("synthetic", LocalEvidenceSpecialistOutput, 1024, 60, stage="Neurology")
    event = json.loads((diagnostics.directory / "dispatch-01.json").read_text())
    assert event["termination_reason"] == "local_runtime"
    assert event["response_length_characters"] == len("partial synthetic completion")
    assert event["raw_truncated"] is True
    assert (diagnostics.directory / "dispatch-01.raw").read_bytes() == b"partial "


def test_modelcalls_keeps_validation_failure_unaccepted_and_records_location(tmp_path):
    class ControlledInvoker:
        def __init__(self):
            self.diagnostics = local_llm.PrivateResponseDiagnostics(tmp_path / "private")
            dispatch = self.diagnostics.begin(stage="Neurology", schema_sha256="c" * 64, cap=1024)
            self.diagnostics.response(dispatch, raw="{}", termination="complete", stop="eos",
                                      truncated=False, produced=1, json_state="valid_json")

        def __call__(self, _request):
            return ModelResponse({}, usage={"input_tokens": 2, "output_tokens": 1}, finish_reason="STOP")

        def record_validation_failure(self, *, stage, schema, category, locations):
            self.diagnostics.validation_failure(stage=stage,
                schema_sha256=local_llm._schema_fingerprint(schema), category=category, locations=locations)

    invoker = ControlledInvoker()
    calls = ModelCalls(Settings(planner_model=local_llm.MODEL, max_attempts=3), invoker,
                       monotonic() + 60, local=True)
    output, reason = calls.invoke("Neurology", "synthetic", "synthetic prompt", LocalEvidenceSpecialistOutput)
    assert output is None and reason == "validation"
    assert calls.stages["Neurology"]["attempt_count"] == 1
    validation = json.loads((invoker.diagnostics.directory / "dispatch-01.validation.json").read_text())
    assert validation["validation_category"] == "schema_validation"
    assert any("assessment" in row["location"] for row in validation["error_locations"])
