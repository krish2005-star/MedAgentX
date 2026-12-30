"""Controlled tests for the independently bound D-CUSTOM specialist contract."""

from datetime import datetime, timezone
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from langchain_core.exceptions import OutputParserException

from app import local_patient
from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.main import run_planner
from app.rag.context import RetrievalConfig
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf
from app.schemas import (DEFAULT_SPECIALIST_RESPONSE_CONTRACT, LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT,
                         LocalEvidenceSpecialistOutput)
from app.specialists._shared import validate_assessment
from app.config import Settings


ROLES = ("Cardiology", "Neurology", "Pulmonology", "Gastroenterology", "GeneralMedicine")


def intake():
    return PatientIntake.model_validate({
        "age": 59, "gender": "Fictional patient", "chief_complaint": "Synthetic abdominal discomfort.",
        "symptoms": "Synthetic intermittent discomfort and nausea.", "duration": "Three fictional days.",
        "severity": "Mild in this fictional case.", "progression": "Unchanged.",
        "conditions": "No history supplied.", "medications": "None supplied.",
        "allergies": "Unknown.", "vitals": "Not supplied.", "investigations": "Not supplied.",
        "additional": "Synthetic test data.", "warning_signs": False, "synthetic": True,
    })


def planner_payload(roles):
    count = len(roles)
    return {
        "case_summary": "Controlled fictional assessment.",
        "complexity": "LOW" if count == 1 else "MEDIUM" if count == 2 else "HIGH",
        "selected_specialists": list(roles), "requires_multi_specialist": count > 1,
        "routing_rationale": "Controlled test routing based on the synthetic case.",
        "specialist_tasks": [{"specialist": role, "tasks": [f"Assess the supplied synthetic concern for {role}."]}
                             for role in roles],
    }


def differential_payload(role, status="tentative", *, evidence_id=None):
    payload = {
        "specialist": role, "assessment": f"Provisional {role} assessment.",
        "possible_conditions": [] if status == "insufficient" else ["Provisional possibility from supplied findings"],
        "supporting_findings": ["Synthetic symptom reported in intake."],
        "missing_information": ["Focused examination and relevant investigations are not supplied."],
        "risk_level": "UNCERTAIN", "rationale": "The supplied synthetic data is incomplete.",
        "limitations": ["This controlled result is not a clinical conclusion."],
        "evidence_supported_conditions": [], "evidence_supported_findings": [],
        "differential_status": status,
    }
    if evidence_id:
        payload["evidence_supported_conditions"] = [{
            "statement": payload["possible_conditions"][0], "evidence_ids": [evidence_id],
        }]
        payload["differential_status"] = "evidence_supported"
    return payload


class ControlledInvoker:
    def __init__(self, roles, status="tentative", evidence_id=None):
        self.roles = roles
        self.status = status
        self.evidence_id = evidence_id
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if request.stage == "planner":
            return ModelResponse(planner_payload(self.roles))
        return ModelResponse(differential_payload(request.stage, self.status, evidence_id=self.evidence_id))


def run(roles, *, status="tentative", evidence_id=None, retrieval=None, report=False):
    invoker = ControlledInvoker(roles, status, evidence_id)
    result = run_planner(
        intake().case_text(), settings=Settings(planner_model="controlled-local", request_timeout=60,
            run_budget=900, max_attempts=1), invoker=invoker, retrieval=retrieval,
        consensus=ConsensusConfig(mode="deterministic"), critic=CriticConfig(mode="deterministic"),
        report=report, local_provider=True,
        specialist_response_contract=LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT,
    )
    return result, invoker


@pytest.mark.parametrize("role", ROLES)
def test_each_specialist_uses_independent_structured_differential_contract(role):
    result, invoker = run((role,))
    assert [request.stage for request in invoker.requests] == ["planner", role]
    assert invoker.requests[1].schema is LocalEvidenceSpecialistOutput
    assert result["specialist_outputs"][role].differential_status == "tentative"
    assert result["metadata"]["specialist_response_contract"] == LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT
    assert result["metadata"]["settings"].get("optimize_local") in (None, False)
    assert result["metadata"]["consensus"]["mode"] == "deterministic"
    assert result["metadata"]["critic"]["mode"] == "deterministic"


def test_five_specialist_route_uses_six_calls_and_preserves_provisional_possibilities():
    result, invoker = run(ROLES, report=True)
    assert len(invoker.requests) == 6
    assert set(result["specialist_outputs"]) == set(ROLES)
    assert all(output.possible_conditions and output.differential_status == "tentative"
               for output in result["specialist_outputs"].values())
    report = result["report"]
    assert report.validation_status == "passed"
    assert any(item.kind == "hypothesis" and item.text == "Provisional possibility from supplied findings"
               for item in report.items.values())
    assert any(claim.kind == "hypothesis" and claim.text == "Provisional possibility from supplied findings"
               for claim in result["critic_output"].claims)
    assert report.critic.semantic_performed is False
    assert report.reproducibility.model_settings["specialist_differential_statuses"] == {
        role: "tentative" for role in ROLES
    }
    projection = patient_report(report, intake(), datetime.now(timezone.utc),
                                notice=local_patient.DEMONSTRATION_NOTICE)
    assert any("Provisional possibility from supplied findings" in text
               and "not established" in text
               and "not been checked by the automated evidence review" in text
               for text in projection.sections["Possible medical conditions"])
    pdf = render_patient_pdf(projection)
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    if shutil.which("pdftotext"):
        extracted = subprocess.run(["pdftotext", "-", "-"], input=pdf, capture_output=True, check=True)
        assert b"Provisional possibility from supplied findings" in extracted.stdout


def test_legitimate_abstention_is_preserved_without_conditions():
    result, _ = run(("Neurology",), status="insufficient")
    output = result["specialist_outputs"]["Neurology"]
    assert output.differential_status == "insufficient"
    assert output.possible_conditions == []
    assert output.missing_information


def test_tentative_possibility_can_keep_a_scoped_reference_and_negative_findings():
    identifier = "ev-" + "b" * 24
    payload = differential_payload("Neurology")
    payload["supporting_findings"] = ["No focal weakness was reported in the synthetic intake."]
    payload["evidence_supported_conditions"] = [{
        "statement": payload["possible_conditions"][0], "evidence_ids": [identifier],
    }]
    output = LocalEvidenceSpecialistOutput.model_validate(payload)
    assert output.differential_status == "tentative"
    assert output.cited_evidence_ids() == {identifier}
    assert output.supporting_findings == ["No focal weakness was reported in the synthetic intake."]


def test_evidence_supported_differential_requires_in_scope_retrieval(monkeypatch):
    identifier = "ev-" + "a" * 24

    class Retrieval:
        def __init__(self, _config):
            self.stages = {}
            self.excerpts_by_role = {}

        def retrieve(self, _case, _tasks, role, **_kwargs):
            source = {"evidence_id": identifier, "title": "Synthetic reference", "url": "https://example.test/ref"}
            self.stages[role] = {"status": "available", "sources": [source],
                                 "retrieved_evidence_ids": [identifier], "citation_status": "not_checked"}
            return SimpleNamespace(status="available", payload='[{"evidence_id":"' + identifier + '"}]')

        def metadata(self):
            return {"specialists": self.stages}

        def close(self):
            pass

    monkeypatch.setattr("app.state.RetrievalSession", Retrieval)
    result, invoker = run(("Cardiology",), evidence_id=identifier, retrieval=RetrievalConfig(mode="text"))
    output = result["specialist_outputs"]["Cardiology"]
    assert output.differential_status == "evidence_supported"
    assert output.cited_evidence_ids() == {identifier}
    assert invoker.requests[1].schema is LocalEvidenceSpecialistOutput

    with pytest.raises(OutputParserException, match="absent from its context"):
        validate_assessment(output, "Cardiology", set(), {})


@pytest.mark.parametrize("payload", [
    {"remove_differential_status": True},
    {"differential_status": "tentative", "possible_conditions": []},
    {"differential_status": "insufficient", "possible_conditions": ["Not abstaining"],
     "missing_information": ["Need more data"]},
    {"differential_status": "evidence_supported", "possible_conditions": ["Uncited"],
     "evidence_supported_conditions": []},
    {"differential_status": "unsupported", "possible_conditions": ["Unsupported value"]},
])
def test_missing_or_contradictory_differential_fields_rejected(payload):
    base = differential_payload("Cardiology")
    if payload.pop("remove_differential_status", False):
        base.pop("differential_status")
    base.update(payload)
    with pytest.raises(ValueError):
        LocalEvidenceSpecialistOutput.model_validate(base)


def test_default_and_advanced_paths_keep_their_existing_contracts():
    assert DEFAULT_SPECIALIST_RESPONSE_CONTRACT == "specialist-v1"
    with pytest.raises(ValueError, match="requires local execution"):
        from app.state import RunContext
        RunContext(settings=Settings(planner_model="controlled"), invoker=lambda _request: None,
                   specialist_response_contract=LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT)
