"""Controlled qualification tests for compact local contracts and scheduling."""

import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from app.config import Settings
from app.consensus.local_wire import LocalSynthesis
from app.consensus.schemas import HypothesisContext
from app.critic.local_wire import LocalComparison
from app.critic.schemas import Claim, CriticConfig, Question, VerificationEvidence
from app.critic.verification import validate_findings
from app.critic.workflow import CallBudget
from app.gemini import LocalModelError, ModelCalls, ModelResponse
from app.local_llm import MODEL, structured_diagnostics
from app.local_policy import qualification_reserve
from app.schemas import RoutedPlannerOutput
from app.state import RunContext

TEXT = "ev-" + "1" * 24
GRAPH = "kg-" + "2" * 24
STORY = "case-" + "3" * 16


def test_compact_synthesis_preserves_scoped_attribution_and_abstains():
    data = [HypothesisContext(
        hypothesis_id="item-1", finding_ids=["item-2"], missing_ids=["item-3"], contradictory_ids=["item-4"],
        evidence=[{"evidence_id": TEXT, "specialist": "Inventory"},
                  {"evidence_id": TEXT, "specialist": "Maintenance"}], evidence_status={},
    )]
    wire = LocalSynthesis(priorities=[{"h": 0, "e": [1, 0], "f": [0], "m": [0]}], missing=[0], abstain=False)
    canonical = LocalSynthesis.model_validate_json(wire.model_dump_json()).canonical(data, ["item-3"])
    assert canonical.hypotheses[0].evidence == list(reversed(data[0].evidence))
    assert canonical.hypotheses[0].missing_ids == canonical.priority_missing_ids == ["item-3"]
    assert data[0].contradictory_ids == ["item-4"]
    assert LocalSynthesis(priorities=[], abstain=True).canonical(data, []).hypotheses == []
    with pytest.raises(ValidationError):
        LocalSynthesis(priorities=[], abstain=False)
    for row in ({"h": 1}, {"h": 0, "e": [1, 1]}, {"h": 0, "m": [1]}):
        with pytest.raises(ValueError, match="scope"):
            LocalSynthesis(priorities=[row], abstain=False).canonical(data, ["item-3"])


def test_compact_critic_marks_omitted_claim_unchecked_and_validates_scoped_sources():
    questions = [Question(id="q1", claim_id="c1", question="Any inspection?", specialist="Inventory",
                          evidence_ids=[TEXT, GRAPH]),
                 Question(id="q2", claim_id="c2", question="Any tag?", specialist="Maintenance",
                          evidence_ids=[TEXT])]
    claims = {q.claim_id: Claim(id=q.claim_id, kind="hypothesis", text=q.question) for q in questions}
    registry = {
        TEXT: VerificationEvidence(evidence_id=TEXT, modality="text", source={}, excerpt="Inspection was withheld."),
        GRAPH: VerificationEvidence(evidence_id=GRAPH, modality="graph", source={}),
    }
    item = {"c": 0, "v": "contradicted", "why": "Inspection withheld", "act": "qualify", "o": [0], "x": [0],
            "limits": ["Inspection date uncertain."]}
    def checked(result):
        draft = LocalComparison(results=result).canonical(questions, [STORY])
        validate_findings(draft, {q.claim_id: q for q in questions}, claims, {STORY}, registry)
        return draft
    draft = checked([item])
    assert set(claims) - {row.claim_id for row in draft.findings} == {"c2"}
    assert draft.findings[0].contradictory_evidence_ids == [TEXT]
    assert draft.findings[0].limitations == item["limits"]
    with pytest.raises(ValueError, match="scope"):
        checked([{**item, "c": 1, "o": [1]}])
    with pytest.raises(OutputParserException, match="graph association"):
        checked([{**item, "o": [1]}])
    with pytest.raises(ValidationError):
        LocalComparison(results=[])


def test_safe_partial_diagnostics_do_not_retain_arbitrary_fields_or_strings():
    token = "private generated sentence"
    incomplete = '{"results":[],"' + token + '": "' + token
    recorded = structured_diagnostics(incomplete, LocalComparison, "limit", 512, 512)
    assert recorded["last_completed_top_level_field"] == "results"
    assert recorded["parser_error_character"] is not None
    assert recorded["output_cap_reached"]
    assert recorded["json_state"] == "incomplete_or_invalid_at_cap"
    assert token not in str(recorded)
    assert structured_diagnostics("abcd-efgh-123456" * 4, LocalComparison, "word", 30, 512)["repeated_tail_detected"]


@pytest.mark.parametrize(("stage", "remaining", "timeout"), [
    ("planner", 1800, 115), ("Pulmonology", 1800, 245),
    ("Neurology", 940, 20), ("GeneralMedicine", 920, None),
    ("debate_1_Cardiology", 780, 85), ("consensus", 850, 190),
    ("critic_compare", 400, 250), ("critic_recheck_1", 15, None),
])
def test_qualification_deadline_and_reserved_downstream_time(stage, remaining, timeout):
    dispatched = []
    def invoke(request):
        dispatched.append(request.timeout)
        return ModelResponse({"priorities": [], "abstain": True})
    invoke.qualification = True
    calls = ModelCalls(Settings(planner_model=MODEL, request_timeout=260), invoke, remaining, clock=lambda: 0,
                       local=True, optimize_local=True)
    result, reason = calls.invoke(stage, "toy", "toy", LocalSynthesis)
    if timeout is None:
        assert (result, reason) == (None, "deadline")
        assert not dispatched
        assert remaining <= qualification_reserve(stage)
    else:
        assert result.abstain and not reason and dispatched == [timeout]


@pytest.mark.parametrize("failure", ["local_timeout", "local_runtime", "local_memory"])
def test_qualification_worker_loss_is_not_retried_or_replaced(failure):
    dispatched = []
    def invoke(request):
        dispatched.append(request.stage)
        raise LocalModelError(failure)
    invoke.qualification = True
    calls = ModelCalls(Settings(planner_model=MODEL, request_timeout=260, max_attempts=3),
                       invoke, 1800, clock=lambda: 0, local=True, optimize_local=True)
    assert calls.invoke("consensus", "toy","toy",LocalSynthesis) == (None, failure)
    assert calls.invoke("critic_answer", "toy","toy",LocalSynthesis) == (None, "local_upstream_unavailable")
    assert dispatched == ["consensus"]


def test_critic_refinement_and_recheck_get_independent_reservations():
    observed = []
    def invoke(request):
        observed.append((request.stage, request.timeout))
        return ModelResponse({"priorities": [], "abstain": True})
    invoke.qualification = True
    run = RunContext(settings=Settings(planner_model=MODEL, request_timeout=260, run_budget=1800), invoker=invoke,
                     local_provider=True, optimize_local=True, compact_local=True,
                     critic=CriticConfig(mode="refine"))
    run.clock = lambda: run.started + 1
    budget = CallBudget(run, run.started)
    for stage in ("critic_answer", "critic_compare", "critic_refine_1", "critic_recheck_1"):
        result, reason = budget.call(stage, "toy", "toy", LocalSynthesis, lambda _: None)
        assert result.abstain and not reason
    assert observed == [("critic_answer", 180), ("critic_compare", 250), ("critic_refine_1", 115), ("critic_recheck_1", 95)]


def test_qualification_cannot_extend_the_workflow_deadline():
    def invoke(_):
        pytest.fail("The oversized workflow dispatched a request.")
    invoke.qualification = True
    with pytest.raises(ValueError, match="research deadline"):
        RunContext(settings=Settings(planner_model=MODEL, run_budget=1801), invoker=invoke,
                   local_provider=True, optimize_local=True, compact_local=True)


@pytest.mark.parametrize("consensus_mode", ["rank", "abstain", "reject", "timeout"])
def test_qualification_real_workflow_preserves_reports_and_tracks_partial_verification(consensus_mode):
    import json
    from app.consensus.schemas import ConsensusConfig
    from app.critic.schemas import AnswerBatch, EditBatch, Recheck
    from app.local_wire import CompactSpecialistOutput
    from app.main import run_planner
    from app.report.assembly import ClinicalReport
    from app.report.patient import PatientIntake, patient_report
    from app.report.pdf import render_patient_pdf
    from app.report.render import render_markdown
    from datetime import datetime, timezone

    roles = ["Cardiology", "Neurology", "GeneralMedicine"]
    stages = []
    def invoke(request):
        stages.append(request.stage)
        stage = request.stage
        if request.schema is RoutedPlannerOutput:
            return ModelResponse({"case_summary": "Fictional workshop.", "complexity": "HIGH",
                                  "selected_specialists": roles, "requires_multi_specialist": True,
                                  "routing_rationale": "Three independent workshop concerns.",
                                  "specialist_tasks": [{"specialist": role, "tasks": ["Check a workshop record."]}
                                                       for role in roles]})
        if request.schema is CompactSpecialistOutput:
            return ModelResponse({"role": stage, "summary": "Workshop inventory incomplete.", "rationale": "Two records.",
                                  "risk": "UNCERTAIN", "status": "tentative", "possibilities": [
                                      {"text": f"The {stage} record may be stale.", "refs": []}],
                                  "findings": [{"text": "No direct inspection", "refs": []}],
                                  "gaps": ["Check the lock"], "limits": ["No time stamp"]})
        data = json.loads(request.prompt.split("data (JSON): ", 1)[1])
        if request.schema is LocalSynthesis:
            assert data["hypothesis_context"] and data["priority_missing"]
            if consensus_mode == "timeout":
                raise LocalModelError("local_timeout")
            reference = [{"h": 0}, {"h": 1}]
            if consensus_mode == "reject":
                reference.append({"h": 999})
            return ModelResponse({"priorities": [] if consensus_mode == "abstain" else reference,
                                  "missing": [0], "abstain": consensus_mode == "abstain"})
        if request.schema is AnswerBatch:
            return ModelResponse({"answers": [{"question_id": row["question_id"], "summary": "No corroboration."}
                                              for row in data["questions"]]})
        if request.schema is LocalComparison:
            claim = data["comparisons"][0]["claim"]["id"]
            invoke.selected_claim = claim
            return ModelResponse({"results": [{"c": 0, "v": "insufficient", "why": "No dated record", "act": "qualify"}]})
        if request.schema is EditBatch:
            return ModelResponse({"operations": [{"claim_id": invoke.selected_claim, "action": "qualify"}]})
        if request.schema is Recheck:
            return ModelResponse({"accepted_claim_ids": [invoke.selected_claim]})
        pytest.fail(f"Unexpected stage {stage}")

    invoke.qualification = True
    intake = PatientIntake(synthetic=True, chief_complaint="Fictional workshop inventory", symptoms="Equipment records conflict.")
    result = run_planner(intake.case_text(), settings=Settings(planner_model=MODEL, run_budget=1800, request_timeout=260),
                         invoker=invoke, consensus=ConsensusConfig(mode="single"), critic=CriticConfig(mode="refine"),
                         local_provider=True, optimize_local=True, compact_local=True, report=True)
    report = ClinicalReport.model_validate_json(result["report"].model_dump_json())
    assert report.validation_status == "passed"
    assert result["metadata"]["retry_count"] == 0
    assert all(role in stages for role in roles)
    patient = patient_report(report, intake, datetime.now(timezone.utc))
    assert render_patient_pdf(patient).startswith(b"%PDF") and "Workshop" in render_markdown(report)
    if consensus_mode == "timeout":
        assert not any(stage.startswith("critic_") for stage in stages)
        assert report.status == "degraded"
        assert report.critic.coverage.checked == 0
    else:
        assert {"critic_refine_1", "critic_recheck_1"} <= set(stages)
        assert report.critic.coverage.checked == 1
        assert report.critic.coverage.unchecked > 0
        assert report.critic.coverage.reverified == 1
    if consensus_mode == "abstain":
        assert report.consensus.reason == "explicit_abstention"
        assert report.consensus.synthesis.hypotheses == []
    if consensus_mode == "reject":
        assert report.consensus.status == "fallback"
