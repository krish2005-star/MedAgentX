"""Controlled regressions for the versioned D-CUSTOM condition contract."""

import json
from pathlib import Path
from contextlib import nullcontext
from hashlib import sha256
from time import monotonic

import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from app.schemas import LocalEvidenceSpecialistOutput, LocalStructuredSpecialistOutput
from app.specialists._shared import validate_assessment
from app import local_llm


EV = "ev-" + "a" * 24
KG = "kg-" + "b" * 24
ROLES = ("Cardiology", "Neurology", "Pulmonology", "Gastroenterology", "GeneralMedicine")


def wire(role="Neurology", *, conditions=None, status="insufficient", gaps=None):
    return {
        "specialist": role,
        "assessment": "Controlled synthetic assessment; not a confirmed diagnosis.",
        "conditions": conditions or [],
        "supporting_findings": ["Synthetic reported symptom."],
        "evidence_supported_findings": [],
        "missing_information": gaps if gaps is not None else (["A clinical examination was not supplied."]
                                                               if status == "insufficient" else []),
        "risk_level": "UNCERTAIN",
        "rationale": "Controlled rationale preserving uncertainty.",
        "limitations": ["This fixture is not clinical evidence."],
        "differential_status": status,
    }


def condition(identifier="c1", name="Synthetic possibility", status="tentative", refs=None):
    return {"condition_id": identifier, "name": name,
            "reasoning": "A provisional explanation for the supplied synthetic observation.",
            "support_status": status, "evidence_ids": refs or []}


@pytest.mark.parametrize("role", ROLES)
def test_each_registered_role_converts_one_condition_to_canonical_without_duplicate_text(role):
    response = LocalStructuredSpecialistOutput.model_validate(wire(
        role, conditions=[condition(name=f"{role} synthetic possibility")], status="tentative"))
    canonical = response.canonical()
    assert canonical.specialist == role
    assert canonical.possible_conditions == [response.conditions[0].name]
    assert canonical.evidence_supported_conditions == []


def test_multiple_supported_and_tentative_conditions_map_from_single_source_objects():
    response = LocalStructuredSpecialistOutput.model_validate(wire(
        conditions=[condition("c1", "Supported synthetic possibility", "evidence_supported", [EV]),
                    condition("c2", "Tentative distinct possibility")], status="evidence_supported"))
    canonical = response.canonical()
    assert canonical.possible_conditions == [row.name for row in response.conditions]
    assert [(row.statement, row.evidence_ids) for row in canonical.evidence_supported_conditions] == [
        ("Supported synthetic possibility", [EV])]
    assert "c1 (evidence_supported)" in canonical.rationale
    assert "c2 (tentative)" in canonical.rationale
    validate_assessment(canonical, "Neurology", {EV}, {"ev": {"citation_status": "available"}})


def test_valid_abstention_stays_empty_and_keeps_information_gaps():
    response = LocalStructuredSpecialistOutput.model_validate(wire())
    canonical = response.canonical()
    assert canonical.differential_status == "insufficient"
    assert canonical.possible_conditions == [] and canonical.evidence_supported_conditions == []
    assert canonical.missing_information


@pytest.mark.parametrize("conditions,status", [
    ([condition("c1", "A", "evidence_supported", [EV]), condition("c1", "B")], "evidence_supported"),
    ([condition("c1", "A")], "evidence_supported"),
    ([condition("c1", "A", "evidence_supported", [EV])], "tentative"),
    ([condition("c1", "A", "tentative", [EV])], "tentative"),
])
def test_duplicate_or_contradictory_condition_support_is_rejected(conditions, status):
    with pytest.raises(ValidationError):
        LocalStructuredSpecialistOutput.model_validate(wire(conditions=conditions, status=status))


def test_missing_out_of_scope_and_wrong_identity_fail_after_structured_conversion():
    with pytest.raises(ValidationError):
        LocalStructuredSpecialistOutput.model_validate(wire(
            conditions=[condition("c1", "Supported", "evidence_supported", [])], status="evidence_supported"))
    output = LocalStructuredSpecialistOutput.model_validate(wire(
        conditions=[condition("c1", "Supported", "evidence_supported", [EV])], status="evidence_supported"
    )).canonical()
    with pytest.raises(OutputParserException, match="different specialist"):
        validate_assessment(output, "Cardiology", {EV}, {"ev": {}})
    with pytest.raises(OutputParserException, match="absent from its context"):
        validate_assessment(output, "Neurology", {KG}, {"ev": {"citation_status": "available"}})
    with pytest.raises(ValidationError):
        LocalStructuredSpecialistOutput.model_validate(wire(
            conditions=[condition("c1", "Supported", "evidence_supported", ["outside"])] ,
            status="evidence_supported"))


def test_extra_and_malformed_fields_are_rejected_without_repair():
    payload = wire()
    with pytest.raises(ValidationError):
        LocalStructuredSpecialistOutput.model_validate({**payload, "possible_conditions": ["ignored?"]})
    with pytest.raises(ValidationError):
        LocalStructuredSpecialistOutput.model_validate({**payload, "conditions": [{"condition_id": "c1"}]})


def test_private_r2_responses_reproduce_old_contract_failure_and_new_contract_is_explicitly_structured():
    diagnostic_dir = (Path(__file__).resolve().parents[1] / ".medagentx" /
                      "phase2f-r2-diagnostic-20261229" / "result" / "diagnostics")
    response_paths = [diagnostic_dir / "dispatch-02.raw", diagnostic_dir / "dispatch-03.raw"]
    if not all(path.is_file() for path in response_paths):
        pytest.skip("Private R2 raw-response package is not present in this local checkout.")
    reconciliation = json.loads((diagnostic_dir.parent / "execution-reconciliation.json").read_text(encoding="utf-8"))
    recorded = {row["raw_file"]: row["raw_sha256"] for row in reconciliation.get("events", [])
                if row.get("raw_file")}
    for path in response_paths:
        assert recorded[path.name] == sha256(path.read_bytes()).hexdigest()
        old_response = json.loads(path.read_text(encoding="utf-8"))
        assert old_response["evidence_supported_conditions"]
        with pytest.raises(ValidationError):
            LocalEvidenceSpecialistOutput.model_validate(old_response)

    # A controlled corrected fixture has a single authoritative name per condition;
    # citations and support are carried on that same object, then projected to the
    # legacy canonical representation by code. This is not a replay or a claim that
    # a future genuine model response will pass.
    corrected = LocalStructuredSpecialistOutput.model_validate(wire(
        conditions=[condition("c1", "Controlled supported possibility", "evidence_supported", [EV])],
        status="evidence_supported"))
    canonical = corrected.canonical()
    assert canonical.possible_conditions == [canonical.evidence_supported_conditions[0].statement]
    validate_assessment(canonical, corrected.specialist, {EV}, {"ev": {}})


@pytest.mark.parametrize("raw,terminal", [
    ('{"conditions":', {"stop_type": "eos", "truncated": False}),
    ('{"conditions":[]', {"stop_type": "limit", "truncated": True}),
])
def test_new_contract_native_json_schema_path_rejects_malformed_and_truncated(raw, terminal, monkeypatch, tmp_path):
    diagnostics = local_llm.PrivateResponseDiagnostics(tmp_path / "private", capture_raw=True)
    runtime = local_llm.LocalRuntime(diagnostics=diagnostics)
    monkeypatch.setattr(runtime, "_deadline", lambda _: nullcontext(monotonic() + 60))
    monkeypatch.setattr(runtime, "_tokens", lambda *_: ([1, 2], "controlled"))
    request = {}

    def completion(args, _deadline, _cap):
        request.update(args)
        return raw, {**terminal, "tokens_evaluated": 2, "tokens_predicted": 2}, monotonic()

    monkeypatch.setattr(runtime, "_completion", completion)
    response = runtime.generate("synthetic", LocalStructuredSpecialistOutput, 1024, 60, stage="Neurology")
    assert response.invalid is True
    assert request["json_schema"] == LocalStructuredSpecialistOutput.model_json_schema()
    assert "grammar" not in request
    event = json.loads((diagnostics.directory / "dispatch-01.json").read_text())
    assert event["schema_sha256"] == local_llm._schema_fingerprint(LocalStructuredSpecialistOutput)
    assert event["termination_reason"] in {"invalid_or_incomplete", "token_limit"}
    assert (diagnostics.directory / "dispatch-01.raw").read_text() == raw
