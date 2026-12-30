"""Controlled D-CUSTOM semantic Critic contract, budget and report tests."""

from datetime import datetime, timezone

import pytest
from langchain_core.exceptions import OutputParserException

from app.config import Settings
from app.consensus.local_wire import D_CUSTOM_SYNTHESIS_PROFILE
from app.consensus.schemas import ConsensusConfig
from app.critic.local_wire import D_CUSTOM_COMPARE_PROMPT, D_CUSTOM_CRITIC_PROFILE, DCustomComparison
from app.critic.schemas import Claim, Question, SemanticFinding, VerificationEvidence
from app.critic.verification import validate_findings
from app.critic.workflow import D_CUSTOM_COMPARE_PROMPT as _BOUND_PROMPT
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.main import run_planner
from app.report.demo import _fixture
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf

ROLES = ("Cardiology", "Neurology", "Pulmonology", "Gastroenterology", "GeneralMedicine")
CASE = PatientIntake.model_validate({
    "age": 57, "gender": "Fictional", "chief_complaint": "Synthetic abdominal discomfort.",
    "symptoms": ("Fictional chest discomfort, dizziness and occasional left arm numbness; the intake also "
                 "records no left arm numbness, cough with wheezing, abdominal discomfort, and hypertension "
                 "and diabetes."), "synthetic": True,
}).case_text()


def _payload(request):
    return __import__("json").loads(request.prompt.split("Critic data (JSON): ", 1)[1])


def _comparison(request, behavior):
    payload = _payload(request)
    rows = payload["comparisons"]
    results = []
    for index, row in enumerate(rows):
        claim = row["claim"]
        kind = claim["kind"]
        verdict = behavior.get(kind, "insufficient")
        selected_case = [0] if payload.get("case") and verdict in ("supported", "contradicted") else []
        results.append({"c": index, "v": verdict, "why": f"Controlled {verdict} review for {kind}.",
                        "act": "clinical_review", "s": [], "o": [], "x": selected_case,
                        "limits": ["Fictional controlled response; not clinical validation."]})
    return {"results": results}


def execute(monkeypatch, roles=("GeneralMedicine",), *, behavior=None, invalid=None, partial=False,
            patient_case=CASE):
    from app.report.demo import _fixture

    seen = []

    def provider(request):
        seen.append(request.stage)
        if request.stage == "planner":
            return ModelResponse({
                "case_summary": "Controlled synthetic case.",
                "complexity": "HIGH" if len(roles) > 2 else "MEDIUM",
                "selected_specialists": list(roles), "requires_multi_specialist": len(roles) > 1,
                "routing_rationale": "Controlled role-selection fixture.",
                "specialist_tasks": [{"specialist": role, "tasks": [f"Review the case for {role}."]}
                                     for role in roles],
            })
        if request.stage == "critic_compare":
            assert "graph association" in request.prompt.casefold()
            compared = _payload(request)["comparisons"]
            assert all("specialist_contributions" in row and "consensus_context" in row
                       and "sources" in row for row in compared)
            if invalid == "timeout":
                raise TimeoutError("controlled Critic timeout")
            value = _comparison(request, behavior or {})
            if partial:
                value["results"] = value["results"][:1]
            if invalid == "citation":
                value["results"][0]["s"] = [999]
            if invalid == "claim_index":
                value["results"][0]["c"] = 999
            if invalid == "extra_claim":
                value["results"][0]["new_observation"] = "Invented finding"
            return ModelResponse(value)
        if request.stage == "critic_answer":
            payload = _payload(request)
            return ModelResponse({"answers": [
                {"question_id": row["question_id"], "summary": "Only the supplied context was considered.",
                 "evidence_ids": [], "case_statement_ids": []}
                for row in payload["questions"]
            ]})
        return _fixture(request, "full", roles, patient_case)

    result = run_planner(
        patient_case, case_id="phase2d-controlled", settings=Settings(planner_model="controlled-local",
            request_timeout=240, run_budget=2400, max_attempts=1), invoker=provider,
        consensus=ConsensusConfig(mode="single", synthesis_attempts=1, timeout_seconds=180),
        critic=CriticConfig(mode="cove", max_claims=6, max_questions=6, max_provider_attempts=2,
                            retrieve_extra=False, max_retrieval_operations=0,
                            attempts_per_stage=1, max_iterations=0, timeout_seconds=420),
        report=True, local_provider=True, specialist_response_contract="local-evidence-differential-v1",
        consensus_profile=D_CUSTOM_SYNTHESIS_PROFILE, max_model_invocations=9,
        reserved_model_invocations=2, critic_profile=D_CUSTOM_CRITIC_PROFILE,
    )
    return result, seen


@pytest.mark.parametrize("verdict", ["supported", "contradicted", "insufficient", "unverified"])
def test_dcustom_critic_emits_only_bound_verdicts_and_patient_projection_is_provisional(monkeypatch, verdict):
    result, seen = execute(monkeypatch, behavior={"specialist_finding": verdict})
    critic = result["critic_output"]
    values = {item.verdict for item in critic.findings}
    expected = "unverifiable" if verdict == "unverified" else verdict
    assert expected in values
    assert seen[-2:] == ["critic_answer", "critic_compare"]
    assert result["report"].validation_status == "passed"
    projection = patient_report(result["report"], PatientIntake.model_validate({
        "age": 57, "gender": "Fictional", "chief_complaint": "Synthetic abdominal discomfort.",
        "symptoms": "Synthetic discomfort and nausea.", "synthetic": True,
    }), datetime.now(timezone.utc))
    text = " ".join(projection.sections["Possible medical conditions"]
                     + projection.sections["Overall integrated clinical assessment"])
    assert ("not established" in text or "does not confirm a condition" in text
            or "remains uncertain" in text)
    assert "reviewable assessment statements" in text and "not clinical validation" in text
    pdf = render_patient_pdf(projection)
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")


def test_all_five_specialists_consensus_and_critic_fit_nine_call_ceiling(monkeypatch):
    result, seen = execute(monkeypatch, roles=ROLES)
    assert set(result["specialist_outputs"]) == set(ROLES), (result["errors"], result["planner_output"],
        result["metadata"]["stages"], seen)
    assert seen == ["planner", "Pulmonology", "Cardiology", "Neurology", "Gastroenterology",
                    "GeneralMedicine", "consensus", "critic_answer", "critic_compare"]
    assert result["metadata"]["attempt_count"] == 9
    assert result["metadata"]["critic"]["provider_attempts"] == 2
    assert result["metadata"]["critic"]["unverified_claim_count"] >= 0
    assert result["report"].validation_status == "passed"
    assert result["report"].safety.highest_reported_concern == "HIGH"
    assert result["report"].safety.unresolved_issue_ids
    assert any("Opposing findings noted by the assessment" in text for text in
               patient_report(result["report"], PatientIntake.model_validate({
                   "age": 57, "gender": "Fictional", "chief_complaint": "Synthetic abdominal discomfort.",
                   "symptoms": "Synthetic discomfort and nausea.", "synthetic": True,
               }), datetime.now(timezone.utc)).sections["Possible medical conditions"])
    assert result["report"].reproducibility.model_settings["critic_profile"] == D_CUSTOM_CRITIC_PROFILE


@pytest.mark.parametrize("invalid", ["citation", "claim_index", "extra_claim", "timeout"])
def test_invalid_citations_or_unsupported_semantic_output_fall_back_explicitly(monkeypatch, invalid):
    result, _ = execute(monkeypatch, invalid=invalid)
    output = result["critic_output"]
    assert output.status == "fallback"
    assert not output.findings
    assert output.termination == ("timeout" if invalid == "timeout" else "invalid_verdict")
    assert result["metadata"]["critic"]["semantic_verification_status"] == "not_completed"
    report = result["report"]
    assert report.validation_status == "passed" and report.status == "degraded"
    assert any("semantic Critic did not finish" in item for item in report.limitations)


def test_partial_semantic_coverage_is_labeled_and_unchecked_count_is_explicit(monkeypatch):
    result, _ = execute(monkeypatch, roles=ROLES, partial=True)
    output = result["critic_output"]
    assert output.status == "partial" and output.partial
    assert len(output.findings) < len(output.selected_claim_ids)
    assert result["report"].validation_status == "passed"
    assert result["report"].status == "degraded"
    assert result["metadata"]["critic"]["unverified_claim_count"] > 0
    assert result["metadata"]["critic"]["semantic_verification_status"] == "partial"


def test_unrelated_specialist_observation_is_never_projected_as_patient_reported():
    intake = PatientIntake.model_validate({
        "synthetic": True, "age": 61, "chief_complaint": "Synthetic headache",
        "symptoms": "Intermittent headache for three fictional days.",
        "conditions": "Seasonal allergies", "allergies": "Seasonal pollen allergy",
    })

    def provider(request):
        if request.stage == "planner":
            return ModelResponse({
                "case_summary": "Synthetic headache with seasonal allergies.", "complexity": "LOW",
                "selected_specialists": ["GeneralMedicine"], "requires_multi_specialist": False,
                "routing_rationale": "Controlled patient-provided case.",
                "specialist_tasks": [{"specialist": "GeneralMedicine", "tasks": ["Review provided history."]}],
            })
        return ModelResponse({
            "specialist": request.stage, "assessment": "The cause remains uncertain.",
            "rationale": "Controlled test of source attribution.", "possible_conditions": [],
            "supporting_findings": ["Reported hypertension and diabetes"],
            "missing_information": ["No examination findings were supplied."],
            "risk_level": "UNCERTAIN", "limitations": ["Controlled fixture."],
        })

    result = run_planner(
        intake.case_text(), settings=Settings(planner_model="controlled-local", request_timeout=60,
            run_budget=900, max_attempts=1), invoker=provider, report=True,
        consensus=ConsensusConfig(mode="deterministic"), critic=CriticConfig(mode="deterministic"),
    )
    claim_text = "Reported hypertension and diabetes"
    assert any(claim.text == claim_text for claim in result["critic_output"].claims)
    assert any(item.text == claim_text for item in result["report"].items.values())
    projection = patient_report(result["report"], intake, datetime.now(timezone.utc))
    assert projection.facts["Medical conditions"] == "Seasonal allergies"
    assert projection.facts["Allergies"] == "Seasonal pollen allergy"
    assert claim_text not in "\n".join(projection.facts.values())
    assert any(claim_text in line and "not confirmed as information you provided" in line
               for line in projection.sections["Overall integrated clinical assessment"])


def test_full_patient_report_is_integrated_exact_and_matches_paginated_pdf(monkeypatch):
    import shutil
    from subprocess import check_output

    intake = PatientIntake.model_validate({
        "synthetic": True, "age": 61, "gender": "Fictional patient", "chief_complaint": "Synthetic headache",
        "symptoms": "Intermittent synthetic headache, no vision change reported.", "duration": "Three fictional days",
        "severity": "Moderate by patient report", "progression": "Unchanged since onset",
        "conditions": "Fictional history: seasonal allergies", "medications": "Fictional medicine A, 5 mg",
        "allergies": "No known allergies reported", "vitals": "Fictional temperature 36.8 C",
        "investigations": "Fictional test result: not performed", "additional": "X" * 1024,
        "warning_signs": False,
    })
    result, _ = execute(monkeypatch, roles=ROLES, patient_case=intake.case_text())
    general_medicine = result["specialist_outputs"]["GeneralMedicine"]
    assert not general_medicine.possible_conditions
    assert not any("hypertension" in finding.casefold() for finding in general_medicine.supporting_findings)
    assert "Reported hypertension and diabetes" not in result["report"].model_dump_json()
    assert "Reported hypertension and diabetes" not in result["critic_output"].model_dump_json()
    report = patient_report(result["report"], intake, datetime.now(timezone.utc))
    assert report.report_id == result["report"].report_id
    assert list(report.sections) == [
        "Urgency and important safety concerns", "Overall integrated clinical assessment",
        "Possible medical conditions", "Suggested medical specialty for clinician discussion",
        "Further investigations and missing information",
        "Recommended next steps", "Medical references and limitations",
    ]
    for key, label in {
        "age": "Age", "gender": "Gender", "chief_complaint": "Chief complaint", "symptoms": "Symptoms",
        "duration": "Duration", "severity": "Severity", "progression": "Progression",
        "conditions": "Medical conditions", "medications": "Medications", "allergies": "Allergies",
        "vitals": "Vital signs", "investigations": "Investigation results", "additional": "Additional clinical information",
    }.items():
        assert report.facts[label] == str(getattr(intake, key))
    assert report.facts["Warning signs reported"] == "No"
    assert report.facts["Synthetic case confirmed"] == "Yes"
    patient_text = "\n".join([*report.facts.values(), *(line for lines in report.sections.values() for line in lines)])
    assert "No validated possible-condition assessment is available." in patient_text
    assert "unresolved" in patient_text.casefold()
    assert "GeneralMedicine:" not in patient_text and "Specialist assessments" not in report.sections
    assert intake.additional in report.facts["Additional clinical information"]
    assert "seasonal allergies" in patient_text
    assert "Reported hypertension and diabetes" not in patient_text
    assert "seasonal allergies" not in "\n".join(line for values in report.sections.values() for line in values)
    assert "passthrough" not in patient_text.casefold()
    assert "workflow" not in patient_text.casefold()
    assert "fixture" not in patient_text.casefold()
    assert "additional limitation applies" not in patient_text.casefold()

    pdf = render_patient_pdf(report)
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    renderer = shutil.which("pdftotext")
    if renderer:
        text = check_output([renderer, "-layout", "-", "-"], input=pdf).decode()
        normalized_pdf = " ".join(text.split())
        unwrapped_pdf = "".join(text.split())
        for heading in report.sections:
            assert heading in normalized_pdf
        assert report.report_id in normalized_pdf
        assert "".join(intake.additional.split()) in unwrapped_pdf
        assert normalized_pdf.count("Medical references and limitations") == 1
        assert "passthrough" not in normalized_pdf.casefold()
        assert normalized_pdf.index("Urgency and important safety concerns") < normalized_pdf.index(
            "Complete patient-provided information"
        ) < normalized_pdf.index("Overall integrated clinical assessment")
        assert text.count("\f") >= 2


def test_graph_association_alone_cannot_support_patient_hypothesis():
    claim = Claim(id="claim-hypothesis", kind="hypothesis", text="Synthetic condition", specialists=["Cardiology"])
    question = Question(id="question-1", claim_id=claim.id, question="Review", specialist="Cardiology",
                        evidence_ids=["kg-" + "a" * 24])
    graph = VerificationEvidence(evidence_id=question.evidence_ids[0], modality="graph",
        source={"source_node": {"name": "Condition"}, "target_node": {"name": "Finding"},
                "relation": "associated_with"})
    finding = SemanticFinding(claim_id=claim.id, verdict="supported", rationale="The association supports it.",
        action="clinical_review", supporting_evidence_ids=question.evidence_ids,
        case_statement_ids=["case-1"])
    with pytest.raises(OutputParserException, match="text evidence"):
        validate_findings(type("Batch", (), {"findings": [finding]})(), {claim.id: question},
                          {claim.id: claim}, {"case-1"}, {graph.evidence_id: graph})


def test_text_evidence_and_patient_observation_are_both_required_for_supported_hypothesis():
    claim = Claim(id="claim-hypothesis", kind="hypothesis", text="Synthetic condition", specialists=["Cardiology"])
    question = Question(id="question-1", claim_id=claim.id, question="Review", specialist="Cardiology",
                        evidence_ids=["ev-" + "b" * 24])
    text = VerificationEvidence(evidence_id=question.evidence_ids[0], modality="text",
        source={"title": "Controlled reference", "url": "https://example.test/reference"},
        excerpt="A general association described in a controlled fixture.")
    finding = SemanticFinding(claim_id=claim.id, verdict="supported", rationale="Cited general evidence and case.",
        action="clinical_review", supporting_evidence_ids=question.evidence_ids,
        case_statement_ids=["case-1"])
    validate_findings(type("Batch", (), {"findings": [finding]})(), {claim.id: question},
                      {claim.id: claim}, {"case-1"}, {text.evidence_id: text})


def test_claim_scoped_index_cannot_reference_another_claim_evidence():
    first = Question(id="q1", claim_id="c1", question="one", specialist="Cardiology", evidence_ids=["ev-a"])
    second = Question(id="q2", claim_id="c2", question="two", specialist="Cardiology", evidence_ids=["ev-b"])
    response = DCustomComparison.model_validate({"results": [{"c": 0, "v": "supported", "why": "x",
        "act": "flag", "s": [1]}]})
    with pytest.raises(ValueError, match="out-of-scope"):
        response.canonical([first, second], ["case-1"])


def test_consensus_budget_reserves_critic_calls_without_dropping_specialists(monkeypatch):
    from app.report.demo import _fixture
    provider_calls = []

    def provider(request):
        provider_calls.append(request.stage)
        if request.stage == "planner":
            return ModelResponse({
                "case_summary": "Controlled synthetic case.", "complexity": "HIGH",
                "selected_specialists": list(ROLES), "requires_multi_specialist": True,
                "routing_rationale": "Controlled role-selection fixture.",
                "specialist_tasks": [{"specialist": role, "tasks": [f"Review the case for {role}."]}
                                     for role in ROLES],
            })
        return _fixture(request, "full", ROLES)

    result = run_planner(CASE, settings=Settings(
        planner_model="controlled-local", request_timeout=60, run_budget=900, max_attempts=1),
        invoker=provider, consensus=ConsensusConfig(mode="single", synthesis_attempts=1),
        critic=CriticConfig(mode="deterministic"), local_provider=True,
        specialist_response_contract="local-evidence-differential-v1",
        consensus_profile=D_CUSTOM_SYNTHESIS_PROFILE, max_model_invocations=8,
        reserved_model_invocations=2)
    assert set(result["specialist_outputs"]) == set(ROLES)
    assert result["consensus_output"].reason == "call_budget_exhausted"
    assert "consensus" not in provider_calls


def test_critic_profile_rejects_less_than_nine_or_retry_budget():
    with pytest.raises(ValueError, match="separately bounded profile"):
        run_planner(CASE, settings=Settings(planner_model="controlled", max_attempts=1),
                    invoker=lambda _request: None, local_provider=True,
                    consensus=ConsensusConfig(mode="single", synthesis_attempts=1),
                    specialist_response_contract="local-evidence-differential-v1",
                    consensus_profile=D_CUSTOM_SYNTHESIS_PROFILE, max_model_invocations=8,
                    reserved_model_invocations=2, critic_profile=D_CUSTOM_CRITIC_PROFILE,
                    critic=CriticConfig(mode="cove", max_provider_attempts=2, attempts_per_stage=1,
                                        max_iterations=0))


def test_extended_critic_deadline_is_private_to_dcustom_profile():
    with pytest.raises(ValueError, match="extended Critic deadline"):
        run_planner(CASE, settings=Settings(planner_model="controlled", max_attempts=1),
                    invoker=lambda _request: None, local_provider=True,
                    critic=CriticConfig(mode="cove", timeout_seconds=420))


def test_dcustom_critic_answer_reserves_comparison_deadline():
    from app.critic.workflow import CallBudget

    class FakeCalls:
        deadline = 1_000.0

        def __init__(self):
            self.stages = {}
            self.deadlines = []

        def invoke(self, stage, _prompt, _template, _schema, _check, *, attempt_limit, deadline):
            self.deadlines.append((stage, deadline, attempt_limit))
            self.stages[stage] = {"attempt_count": 1, "attempts": [], "retry_count": 0, "reason": None}
            return object(), None

    class FakeRun:
        def __init__(self):
            self.calls = FakeCalls()
            self.clock = lambda: 0.0
            self.optimize_local = False
            self.local_qualification = False
            self.local_constraints = False
            self.critic_config = CriticConfig(mode="cove", max_provider_attempts=2,
                attempts_per_stage=1, max_iterations=0, timeout_seconds=420)
            self.max_model_invocations = 9
            self.stages = {}
            self.critic_profile = D_CUSTOM_CRITIC_PROFILE

        def prepare(self):
            return self.calls

    run = FakeRun()
    budget = CallBudget(run, 0.0)
    budget.call("critic_answer", "prompt", "template", object, lambda _value: None)
    budget.call("critic_compare", "prompt", "template", object, lambda _value: None)
    assert run.calls.deadlines == [("critic_answer", 240.0, 1), ("critic_compare", 420.0, 1)]


def test_semantic_profile_binds_actual_prompts_and_schemas(monkeypatch):
    from app.local_patient import CUSTOM_DEMONSTRATION_STAGE, proposal
    intake = PatientIntake.model_validate({"synthetic": True, "chief_complaint": "Synthetic complaint."})
    monkeypatch.setattr("app.local_patient.evidence_config", lambda: (object(), object()))
    monkeypatch.setattr("app.local_patient.evidence_fingerprints", lambda *_: {
        "text_sha256": "1" * 64, "graph_sha256": "2" * 64,
        "bge_index_sha256": "3" * 64, "bge_model": {"revision": "controlled"},
    })
    monkeypatch.setattr("app.local_patient.source_fingerprint", lambda: "4" * 64)

    assert _BOUND_PROMPT == D_CUSTOM_COMPARE_PROMPT
    # Binding-generation coverage lives in test_local_custom; this makes the semantic profile relation explicit.
    assert D_CUSTOM_CRITIC_PROFILE == "d-custom-semantic-critic-v1"
    draft = proposal(CUSTOM_DEMONSTRATION_STAGE, intake)
    assert draft["critic_profile"] == D_CUSTOM_CRITIC_PROFILE
    assert draft["prompt_sha256"]["critic_compare"]
    assert draft["schema_sha256"]["DCustomComparison"]
