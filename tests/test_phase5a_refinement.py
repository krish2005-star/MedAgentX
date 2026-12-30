"""Controlled verification of the one-cycle D-CUSTOM specialist reassessment path."""

from types import SimpleNamespace
from datetime import datetime, timezone

import pytest

from app.config import Settings
from app.consensus.local_wire import D_CUSTOM_SYNTHESIS_PROFILE
from app.consensus.schemas import ConsensusConfig
from app.critic.local_wire import D_CUSTOM_CRITIC_PROFILE
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.main import run_planner
from app.refinement import reassessment_targets, specialist_reassessment_agent
from app.refinement_policy import D_CUSTOM_REASSESSMENT_PROFILE
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf
from app.schemas import LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT
from app.state import RunContext

ROLES = ("Cardiology", "Neurology", "Pulmonology", "Gastroenterology", "GeneralMedicine")

def _intake():
    return PatientIntake.model_validate({"synthetic": True, "age": 46, "gender": "Fictional patient",
        "chief_complaint": "Synthetic intermittent dizziness", "symptoms": "Intermittent synthetic dizziness and nausea.",
        "duration": "Two fictional days", "severity": "Mild in this fixture", "progression": "Unchanged",
        "conditions": "Not supplied", "medications": "Not supplied", "allergies": "Not supplied",
        "vitals": "Not supplied", "investigations": "Not supplied", "additional": "Controlled test",
        "warning_signs": False})


CASE = _intake().case_text()


def _planner(roles):
    return {
        "case_summary": "Controlled fictional case.",
        "complexity": "HIGH" if len(roles) > 2 else "MEDIUM",
        "selected_specialists": list(roles),
        "requires_multi_specialist": len(roles) > 1,
        "routing_rationale": "Controlled fixture routing; not a clinical decision.",
        "specialist_tasks": [{"specialist": role, "tasks": [f"Review the supplied case as {role}."]}
                             for role in roles],
    }


def _specialist(role, name):
    return {
        "specialist": role,
        "assessment": f"A provisional synthetic assessment from {role}.",
        "conditions": [{"condition_id": "c1", "name": name,
                        "reasoning": "The fictional symptom warrants cautious consideration.",
                        "support_status": "tentative", "evidence_ids": []}],
        "supporting_findings": ["Intermittent synthetic dizziness"],
        "evidence_supported_findings": [],
        "missing_information": ["No examination or investigation results were supplied."],
        "risk_level": "UNCERTAIN",
        "rationale": "The supplied fictional information does not establish a cause.",
        "limitations": ["Controlled fixture only."],
        "differential_status": "tentative",
    }


def _consensus(payload):
    priorities = []
    for index, context in enumerate(payload["hypothesis_context"]):
        priorities.append({"h": index, "f": list(range(len(context["finding_ids"]))),
                           "c": list(range(len(context["contradictory_ids"]))),
                           "m": list(range(len(context["missing_ids"]))),
                           "e": list(range(len(context["evidence"])))})
    return {"priorities": priorities, "missing": [], "abstain": not bool(priorities)}


class RefinementInvoker:
    def __init__(self, roles, *, trigger=True, fail_reassessment=False):
        self.roles = tuple(roles)
        self.trigger = trigger
        self.fail_reassessment = fail_reassessment
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if request.stage == "planner":
            return ModelResponse(_planner(self.roles))
        if request.stage == "consensus" or request.stage == "consensus_reassessment_1":
            payload = request.prompt.split("Consensus data (JSON): ", 1)[1]
            import json
            return ModelResponse(_consensus(json.loads(payload)))
        if request.stage.endswith("critic_answer"):
            import json
            payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
            return ModelResponse({"answers": [
                {"question_id": row["question_id"],
                 "summary": "The controlled evidence review is limited."}
                for row in payload["questions"]
            ]})
        if request.stage.endswith("critic_compare"):
            import json
            payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
            results = []
            for index, row in enumerate(payload["comparisons"]):
                action = "request_information" if self.trigger else "qualify"
                results.append({"c": index, "v": "insufficient", "why": "The controlled evidence is insufficient.",
                                "act": action, "s": [], "o": [], "x": [], "limits": []})
            return ModelResponse({"results": results})
        if request.stage.startswith("reassessment_1_"):
            if self.fail_reassessment:
                return ModelResponse({"malformed": "not the required structured specialist response"})
            role = request.stage.removeprefix("reassessment_1_")
            return ModelResponse(_specialist(role, "Reconsidered synthetic possibility"))
        role = request.stage
        return ModelResponse(_specialist(role, "Initial synthetic possibility"))


def execute(roles, *, trigger=True, fail_reassessment=False):
    invoker = RefinementInvoker(roles, trigger=trigger, fail_reassessment=fail_reassessment)
    result = run_planner(
        CASE,
        settings=Settings(planner_model="controlled-local", request_timeout=240,
                          run_budget=4500, max_attempts=1),
        invoker=invoker,
        consensus=ConsensusConfig(mode="single", synthesis_attempts=1, timeout_seconds=180),
        critic=CriticConfig(mode="cove", max_claims=6, max_questions=6, max_provider_attempts=2,
                            attempts_per_stage=1, max_iterations=0, max_retrieval_operations=0,
                            context_bytes=24_576,
                            timeout_seconds=420),
        local_provider=True,
        specialist_response_contract=LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT,
        consensus_profile=D_CUSTOM_SYNTHESIS_PROFILE,
        max_model_invocations=17,
        reserved_model_invocations=10,
        critic_profile=D_CUSTOM_CRITIC_PROFILE,
        refinement_profile=D_CUSTOM_REASSESSMENT_PROFILE,
        report=True,
    )
    return result, invoker


@pytest.mark.parametrize("role", ROLES)
def test_each_registered_specialist_can_receive_a_targeted_reassessment(role):
    result, invoker = execute((role,))
    assert result["refinement_outcome"]["status"] == "complete"
    assert result["refinement_outcome"]["target_specialists"] == [role]
    assert result["refinement_outcome"]["successful_specialists"] == [role]
    assert f"reassessment_1_{role}" in result["metadata"]["stages"]
    assert result["metadata"]["stages"][f"reassessment_1_{role}"]["status"] == "success"
    assert result["specialist_outputs"][role].possible_conditions == ["Initial synthetic possibility"]
    assert result["reassessment_outputs"][role].possible_conditions == ["Reconsidered synthetic possibility"]
    assert result["consensus_output"].method == "llm"
    assert result["critic_output"].original_consensus_ref
    assert result["metadata"]["attempt_count"] == 9
    assert result["metadata"]["retry_count"] == 0
    assert [request.stage for request in invoker.requests].count("consensus_reassessment_1") == 1
    assert [request.stage for request in invoker.requests].count("critic_reverification_critic_answer") == 1
    assert [request.stage for request in invoker.requests].count("critic_reverification_critic_compare") == 1


def test_five_specialists_fit_the_seventeen_call_one_cycle_budget_and_revised_content_reaches_reports():
    result, invoker = execute(ROLES)
    stages = [request.stage for request in invoker.requests]
    assert len(stages) == 17 and result["metadata"]["attempt_count"] == 17
    assert sum(stage.startswith("reassessment_1_") for stage in stages) == 5
    assert stages.count("consensus") == stages.count("consensus_reassessment_1") == 1
    assert stages.count("critic_answer") == stages.count("critic_compare") == 1
    assert stages.count("critic_reverification_critic_answer") == 1
    assert stages.count("critic_reverification_critic_compare") == 1
    assert set(result["refinement_outcome"]["successful_specialists"]) == set(ROLES)
    assert result["report"].validation_status == "passed"
    trace = result["report"].reproducibility.model_settings["refinement"]
    assert set(trace["reassessed_specialists"]) == set(ROLES)
    assert trace["initial_consensus"] and trace["initial_critic"] and trace["revised_consensus"]
    assert trace["reverification_critic"]
    assert result["report"].reproducibility.model_settings["refinement_budget"] == {
        "max_cycles": 1, "model_invocation_ceiling": 17, "reserved_downstream_invocations": 10,
    }
    projected = patient_report(result["report"], _intake(), datetime.now(timezone.utc))
    pdf = render_patient_pdf(projected)
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert "Reconsidered synthetic possibility" in "\n".join(projected.sections["Possible medical conditions"])
    assert "Initial synthetic possibility" not in "\n".join(projected.sections["Possible medical conditions"])


def test_no_material_reassessment_disposition_does_not_dispatch_an_extra_cycle():
    result, invoker = execute(("GeneralMedicine",), trigger=False)
    stages = [request.stage for request in invoker.requests]
    assert result["refinement_outcome"]["status"] == "not_required"
    assert not result["refinement_outcome"]["target_specialists"]
    assert stages == ["planner", "GeneralMedicine", "consensus", "critic_answer", "critic_compare"]
    assert result["metadata"]["stages"]["consensus_reassessment_1"]["status"] == "skipped"
    assert result["metadata"]["stages"]["critic_reverification_answer"]["status"] == "skipped"


def test_failed_reassessment_is_explicit_and_keeps_the_prior_assessment_and_consensus():
    result, invoker = execute(("Neurology",), fail_reassessment=True)
    assert result["refinement_outcome"]["status"] == "failed"
    assert result["metadata"]["stages"]["reassessment_1_Neurology"]["reason"] == "validation"
    assert result["specialist_outputs"]["Neurology"].possible_conditions == ["Initial synthetic possibility"]
    assert result["consensus_output"] == result["initial_consensus_output"]
    assert not any(request.stage.startswith("critic_reverification_") for request in invoker.requests)
    assert result["report"].status == "degraded"
    assert any("reassessment did not complete" in item for item in result["report"].limitations)


def test_reassessment_budget_exhaustion_is_recorded_before_any_targeted_dispatch():
    settings = Settings(planner_model="controlled-local", request_timeout=240, run_budget=4500, max_attempts=1)
    run = RunContext(settings=settings, invoker=lambda _request: None, local_provider=True,
                     consensus=ConsensusConfig(mode="single", synthesis_attempts=1),
                     critic=CriticConfig(mode="cove", max_provider_attempts=2, attempts_per_stage=1,
                                         max_iterations=0, max_retrieval_operations=0, timeout_seconds=420),
                     specialist_response_contract=LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT,
                     consensus_profile=D_CUSTOM_SYNTHESIS_PROFILE, max_model_invocations=17,
                     reserved_model_invocations=10, critic_profile=D_CUSTOM_CRITIC_PROFILE,
                     refinement_profile=D_CUSTOM_REASSESSMENT_PROFILE)
    run.stages = {f"prior_{index}": {"attempt_count": 1, "retry_count": 0, "attempts": []}
                  for index in range(16)}
    claim_id = "claim-" + "a" * 16
    critic = SimpleNamespace(status="complete", claims=[SimpleNamespace(
        id=claim_id, kind="hypothesis", text="A provisional possibility", specialists=["Cardiology"])],
        findings=[SimpleNamespace(claim_id=claim_id, verdict="insufficient", action="request_information",
                                  rationale="Additional information is needed.", supporting_evidence_ids=[],
                                  contradictory_evidence_ids=[], case_statement_ids=[])])
    state = {"planner_output": SimpleNamespace(selected_specialists=["Cardiology"]),
             "specialist_outputs": {"Cardiology": object()}, "critic_output": critic}
    update = specialist_reassessment_agent(state, SimpleNamespace(context=run))
    assert update["refinement_outcome"]["status"] == "budget_exhausted"
    assert run.stages["reassessment_1_Cardiology"]["reason"] == "call_budget_exhausted"
    assert run.calls is None
    run.close()


@pytest.mark.parametrize("kind", ("risk", "safety_concern"))
def test_specialist_attributed_risk_and_safety_claims_can_trigger_review_without_erasing_them(kind):
    claim_id = "claim-" + "b" * 16
    critic = SimpleNamespace(
        status="complete",
        claims=[SimpleNamespace(id=claim_id, kind=kind, text="A safety concern requires review.",
                                specialists=["Cardiology"])],
        findings=[SimpleNamespace(claim_id=claim_id, verdict="contradicted", action="clinical_review",
                                  rationale="A second review is required.", supporting_evidence_ids=[],
                                  contradictory_evidence_ids=["evidence-1"], case_statement_ids=[])],
    )
    targets = reassessment_targets(critic, {"Cardiology"})
    assert targets["Cardiology"][0]["claim_id"] == claim_id
    assert targets["Cardiology"][0]["contradictory_evidence_ids"] == ["evidence-1"]
