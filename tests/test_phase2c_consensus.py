"""Controlled D-CUSTOM consensus synthesis and call-budget tests."""

from datetime import datetime, timezone
import json

import pytest

from app.consensus.aggregate import HYPOTHESIS_EQUIVALENCE_POLICY
from app.consensus.local_wire import D_CUSTOM_SYNTHESIS_PROFILE, LocalSynthesis
from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.main import run_planner
from app.rag.context import RetrievalConfig
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf
from app.schemas import LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT
from app.config import Settings

ROLES = ("Cardiology", "Neurology", "Pulmonology", "Gastroenterology", "GeneralMedicine")
EVIDENCE_ID = "ev-" + "a" * 24


def fictional_intake():
    return PatientIntake.model_validate({
        "age": 57, "gender": "Fictional patient", "chief_complaint": "Synthetic intermittent discomfort.",
        "symptoms": "Fictional symptoms supplied for controlled testing.", "duration": "Two fictional days.",
        "severity": "Unspecified in this fixture.", "progression": "Not supplied.",
        "conditions": "Not supplied.", "medications": "Not supplied.", "allergies": "Not supplied.",
        "vitals": "Not supplied.", "investigations": "Not supplied.", "additional": "Fixture only.",
        "warning_signs": False, "synthetic": True,
    })


def planner_output(roles):
    return {
        "case_summary": "Controlled synthetic case.", "complexity": "HIGH" if len(roles) > 2 else "MEDIUM",
        "selected_specialists": list(roles), "requires_multi_specialist": len(roles) > 1,
        "routing_rationale": "Controlled fixture routing.",
        "specialist_tasks": [{"specialist": role, "tasks": [f"Review synthetic findings for {role}."]}
                             for role in roles],
    }


class EvidenceSession:
    def __init__(self, _config, available=True):
        self.config = _config
        self.available = available
        self.stages = {}
        self.excerpts_by_role = {}

    def retrieve(self, _case, _tasks, role, **_kwargs):
        status = "available" if self.available else "unavailable"
        source = {"evidence_id": EVIDENCE_ID, "title": "Controlled evidence source",
                  "publisher": "Synthetic test fixture", "url": "https://example.test/evidence"}
        self.stages[role] = {
            "status": status, "reason": None if self.available else "controlled_missing_evidence",
            "retrieved_evidence_ids": [EVIDENCE_ID] if self.available else [],
            "sources": [source] if self.available else [], "citation_status": "not_checked",
        }
        return type("Evidence", (), {
            "status": status,
            "payload": json.dumps([source] if self.available else []),
        })()

    def metadata(self):
        return {"mode": "controlled", "specialists": self.stages}

    def close(self):
        pass


class ControlledDcustomInvoker:
    def __init__(self, roles, *, conditions=None, findings=None, synth=None, evidence=False):
        self.roles = tuple(roles)
        self.conditions = conditions or {}
        self.findings = findings or {}
        self.synth = synth
        self.evidence = evidence
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if request.stage == "planner":
            return ModelResponse(planner_output(self.roles))
        if request.stage == "consensus":
            payload = json.loads(request.prompt.split("Consensus data (JSON): ", 1)[1])
            if self.synth is not None:
                return ModelResponse(self.synth(payload))
            contexts = payload["hypothesis_context"]
            priorities = []
            for index, context in enumerate(contexts):
                priorities.append({
                    "h": index,
                    "f": list(range(len(context["finding_ids"]))),
                    "c": list(range(len(context["contradictory_ids"]))),
                    "m": list(range(len(context["missing_ids"]))),
                    "e": list(range(len(context["evidence"]))),
                })
            return ModelResponse({"priorities": priorities, "missing": [], "abstain": not bool(priorities)})
        role = request.stage
        condition = self.conditions.get(role, f"Provisional {role} possibility")
        finding = self.findings.get(role, "Synthetic reported finding is present")
        cited = self.evidence and EVIDENCE_ID in request.prompt
        output = {
            "specialist": role, "assessment": f"Provisional assessment by {role}.",
            "possible_conditions": [condition], "supporting_findings": [finding],
            "missing_information": ["A focused examination and relevant investigation results are not supplied."],
            "risk_level": "HIGH" if role == "Cardiology" else "LOW",
            "rationale": "This is a fictional structured response; clinical review is required.",
            "limitations": ["Controlled fixture; not a clinical verification."],
            "differential_status": "evidence_supported" if cited else "tentative",
            "evidence_supported_conditions": ([{"statement": condition, "evidence_ids": [EVIDENCE_ID]}]
                                              if cited else []),
        }
        return ModelResponse(output)


def execute(monkeypatch, roles, *, conditions=None, findings=None, synth=None, evidence=False,
            evidence_available=True, report=True):
    monkeypatch.setattr("app.state.RetrievalSession",
                        lambda config: EvidenceSession(config, available=evidence_available))
    invoker = ControlledDcustomInvoker(roles, conditions=conditions, findings=findings,
                                      synth=synth, evidence=evidence)
    settings = Settings(planner_model="controlled-local", request_timeout=60, run_budget=900, max_attempts=1)
    result = run_planner(
        fictional_intake().case_text(), settings=settings, invoker=invoker,
        retrieval=RetrievalConfig(mode="text") if evidence else None,
        consensus=ConsensusConfig(mode="single", synthesis_attempts=1),
        critic=CriticConfig(mode="deterministic"), report=report, local_provider=True,
        specialist_response_contract=LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT,
        consensus_profile=D_CUSTOM_SYNTHESIS_PROFILE, max_model_invocations=6,
    )
    return result, invoker


@pytest.mark.parametrize("role", ROLES)
def test_dcustom_single_specialist_runs_one_bounded_indexed_synthesis(monkeypatch, role):
    result, invoker = execute(monkeypatch, (role,))
    assert [item.stage for item in invoker.requests] == ["planner", role, "consensus"]
    assert invoker.requests[-1].schema is LocalSynthesis
    assert result["consensus_output"].method == "llm"
    assert result["consensus_output"].synthesis.hypotheses
    assert result["metadata"]["consensus"]["model_invocations_used"] == 3
    assert result["metadata"]["consensus"]["equivalence_policy"] == HYPOTHESIS_EQUIVALENCE_POLICY


def test_multi_specialist_consolidates_explicit_synonyms_but_keeps_distinct_conditions(monkeypatch):
    result, invoker = execute(
        monkeypatch, ("Cardiology", "GeneralMedicine"),
        conditions={"Cardiology": "heart attack", "GeneralMedicine": "acute myocardial infarction"},
    )
    hypotheses = [item for item in result["consensus_output"].items if item.kind == "hypothesis"]
    assert len(hypotheses) == 1
    assert {entry.original for entry in hypotheses[0].contributions} == {
        "heart attack", "acute myocardial infarction"
    }
    assert hypotheses[0].id in result["consensus_output"].agreement_ids
    assert len([item for item in invoker.requests if item.stage == "consensus"]) == 1

    distinct, _ = execute(
        monkeypatch, ("Cardiology", "GeneralMedicine"),
        conditions={"Cardiology": "heart attack", "GeneralMedicine": "myocarditis"},
    )
    assert len([item for item in distinct["consensus_output"].items if item.kind == "hypothesis"]) == 2


def test_conflicting_findings_risk_safety_and_traceability_survive_synthesis_and_critic(monkeypatch):
    result, _ = execute(
        monkeypatch, ("Cardiology", "Neurology"),
        findings={"Cardiology": "Chest discomfort is present", "Neurology": "No chest discomfort"},
    )
    consensus = result["consensus_output"]
    assert any(issue.kind == "explicit_contradiction" for issue in consensus.issues)
    assert any(issue.kind == "risk_difference" for issue in consensus.issues)
    assert consensus.highest_reported_risk == "HIGH"
    assert "Cardiology" in consensus.high_risk_specialists
    choice = consensus.synthesis.hypotheses[0]
    assert choice.contradictory_finding_ids
    report = result["report"]
    assert report.validation_status == "passed"
    assert report.critic.semantic_performed is False
    assert report.safety.highest_reported_concern == "HIGH"
    assert any(issue.kind == "explicit_contradiction" for issue in report.issues.values())
    projection = patient_report(report, fictional_intake(), datetime.now(timezone.utc))
    assert any("Opposing findings noted by the assessment" in item
               for item in projection.sections["Possible medical conditions"])
    pdf = render_patient_pdf(projection)
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")


def test_evidence_references_missing_evidence_and_report_pdf_are_scoped(monkeypatch):
    result, invoker = execute(monkeypatch, ("Cardiology",), evidence=True)
    output = result["consensus_output"]
    assert output.synthesis.hypotheses[0].evidence[0].evidence_id == EVIDENCE_ID
    assert output.synthesis.hypotheses[0].evidence[0].specialist == "Cardiology"
    assert result["report"].validation_status == "passed"
    assert EVIDENCE_ID in result["report"].evidence
    assert len([item for item in invoker.requests if item.stage == "consensus"]) == 1

    no_evidence, _ = execute(monkeypatch, ("Cardiology",), evidence=True, evidence_available=False)
    assert any(issue.kind == "missing_evidence" for issue in no_evidence["consensus_output"].issues)
    assert no_evidence["report"].validation_status == "passed"


def test_explicit_consensus_abstention_keeps_deterministic_inventory(monkeypatch):
    def abstain(payload):
        return {"priorities": [], "missing": [0], "abstain": True}

    result, _ = execute(monkeypatch, ("Neurology",), synth=abstain)
    output = result["consensus_output"]
    assert output.method == "llm" and output.reason == "explicit_abstention"
    assert output.synthesis.hypotheses == []
    assert any(item.kind == "hypothesis" for item in output.items)
    assert output.unresolved_issue_ids
    assert result["report"].validation_status == "passed"


def test_out_of_scope_consensus_evidence_index_is_rejected(monkeypatch):
    def cite_outside(payload):
        return {"priorities": [{"h": 0, "e": [999]}], "missing": [], "abstain": False}

    result, _ = execute(monkeypatch, ("Cardiology",), evidence=True, synth=cite_outside)
    output = result["consensus_output"]
    assert output.status == "fallback"
    assert output.method == "single_specialist"
    assert output.synthesis is None
    assert result["report"].validation_status == "passed"


@pytest.mark.parametrize("bad_reply", [
    lambda _payload: {"priorities": [{"h": 999}], "missing": [], "abstain": False},
    lambda _payload: {"priorities": [], "missing": [], "abstain": False},
    lambda _payload: {"priorities": [], "missing": [], "abstain": True, "condition": "invented"},
])
def test_invalid_or_unsupported_synthesis_falls_back_without_new_claims(monkeypatch, bad_reply):
    result, invoker = execute(monkeypatch, ("Neurology",), synth=bad_reply)
    output = result["consensus_output"]
    assert output.status == "fallback"
    assert output.method == "single_specialist"
    assert output.synthesis is None
    assert any(item.kind == "hypothesis" for item in output.items)
    assert len([item for item in invoker.requests if item.stage == "consensus"]) == 1
    assert result["report"].validation_status == "passed"


def test_five_specialist_budget_preserves_every_assessment_and_skips_synthesis(monkeypatch):
    result, invoker = execute(monkeypatch, ROLES)
    output = result["consensus_output"]
    assert invoker.requests[0].stage == "planner"
    assert {item.stage for item in invoker.requests} == {"planner", *ROLES}
    assert set(result["specialist_outputs"]) == set(ROLES)
    assert output.status == "fallback" and output.reason == "call_budget_exhausted"
    assert output.method == "deterministic" and output.synthesis is None
    assert result["metadata"]["consensus"]["budget_status"] == "call_limit"
    assert result["metadata"]["consensus"]["model_invocations_used"] == 6
    assert result["report"].validation_status == "passed"


def test_call_ceiling_cannot_be_configured_with_retries_or_adaptive_consensus(monkeypatch):
    from app.state import RunContext

    with pytest.raises(ValueError, match="one attempt per stage"):
        RunContext(Settings(planner_model="controlled", max_attempts=2), lambda _request: None,
                   local_provider=True, specialist_response_contract=LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT,
                   consensus_profile=D_CUSTOM_SYNTHESIS_PROFILE, max_model_invocations=6,
                   consensus=ConsensusConfig(mode="adaptive"))
