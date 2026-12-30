import json

import pytest

from app.config import Settings
from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.kg.context import GraphConfig
from app.main import load_sample_cases, run_planner
from app.rag.context import RetrievalConfig
from app.report.assembly import assemble_report
from app.report.demo import _fixture, demo_graph, run_demo
from app.report.render import render_markdown
from app.report.schemas import ClinicalReport

pytestmark = pytest.mark.integration
CASES = {item["id"]: item["patient_case"] for item in load_sample_cases()}
ROLES = ("Cardiology", "Neurology")


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    return demo_graph(tmp_path_factory.mktemp("report-graph") / "graph.sqlite")


@pytest.mark.parametrize("scenario,status,source", [
    ("full", "complete", "reviewed_consensus"),
    ("single-specialist", "complete", "single_specialist"),
    ("partial-specialist", "partial", "single_specialist"),
    ("consensus-disabled", "degraded", "specialists"),
    ("critic-disabled", "complete", "consensus"),
    ("deterministic-critic", "complete", "consensus"),
    ("semantic", "complete", "consensus"),
    ("unreverified", "degraded", "reviewed_consensus"),
    ("upstream-failure", "failed_upstream", "execution_only"),
])
def test_actual_demo_scenarios(scenario, status, source):
    result = run_demo(scenario)
    report = result["report"]
    assert (report.status, report.source) == (status, source)
    replay = ClinicalReport.model_validate_json(report.model_dump_json())
    assert replay == report and render_markdown(replay) == render_markdown(report)
    assert report.validation_status == "passed"
    assert report.clinical_review_required
    assert result["metadata"]["report"]["provider_attempts"] == 0
    assert report.execution.workflow_status == result["metadata"]["status"]
    if scenario == "full":
        assert report.consensus.method == "llm"
        assert report.consensus.debate_rounds == 1
        assert report.hypothesis_order == "upstream_priority"
        assert report.critic.coverage.reverified == 3
        assert any(item.specialist_claim_ids for item in report.evidence.values())
        assert all(any(origin.stage == "retrieval" for origin in item.origins)
                   for item in report.evidence.values())
    if scenario == "unreverified":
        assert report.critic.coverage.not_reverified == 3
        assert report.critic.coverage.reverified == 0
    if scenario == "partial-specialist":
        assert next(item for item in report.specialists if item.specialist == "Neurology").status == "failed"
        assert len(report.consensus.specialists) == 1
    if scenario == "deterministic-critic":
        coverage = report.critic.coverage
        assert report.critic.structural_status == "passed"
        assert coverage.checked == 0 and coverage.total == coverage.unchecked
        assert coverage.checked_fraction_of_selected is None
    if scenario == "semantic":
        assert report.critic.coverage.verdict_counts == {"insufficient": 3}
        assert report.critic.coverage.checked_fraction_of_selected == 1
        assert report.critic.coverage.checked_fraction_of_eligible == 3 / 7
    if scenario == "upstream-failure":
        assert report.planner is None
        assert report.case.original_text == CASES["case_002"]
        assert not report.evidence


@pytest.mark.parametrize("case,roles", [
    ("case_001", ("Pulmonology",)), ("case_002", ROLES),
    ("case_003", ("Gastroenterology", "GeneralMedicine")),
])
def test_all_existing_cases_and_canonical_roles(case, roles):
    def provider(request):
        role = request.stage
        if role == "planner":
            return ModelResponse({
                "case_summary": "Synthetic fixture.", "complexity": "LOW" if len(roles) == 1 else "HIGH",
                "selected_specialists": list(roles), "routing_rationale": "Controlled fixture.",
                "requires_multi_specialist": len(roles) > 1,
                "specialist_tasks": [{"specialist": name, "tasks": [f"Review {name} concerns."]} for name in roles],
            })
        return ModelResponse({
            "specialist": "Gastroenterologist" if role == "Gastroenterology" else role,
            "assessment": "Controlled assessment.", "rationale": "Synthetic fixture.", "possible_conditions": [],
            "supporting_findings": [], "missing_information": ["Clarify time of onset."], "risk_level": "UNCERTAIN",
        })

    result = run_planner(CASES[case], case_id=case, invoker=provider, report=True)
    report = result["report"]
    assert report.status == "complete"
    assert report.case.original_text == CASES[case]
    assert set(result["specialist_outputs"]) == set(roles)
    assert {item.specialist for item in report.specialists if item.original_assessment} == set(roles)
    assert all(item.assigned_tasks for item in report.specialists if item.selected)


@pytest.mark.parametrize("text_on,graph_on", [(False, False), (True, False), (False, True), (True, True)])
def test_modalities_and_scoped_evidence(graph, text_on, graph_on):
    result = run_planner(
        CASES["case_002"], case_id="case_002", report=True,
        invoker=lambda request: _fixture(request, "full", ROLES),
        retrieval=RetrievalConfig(top_k=2) if text_on else None, knowledge_graph=graph if graph_on else None,
        consensus=ConsensusConfig(mode="deterministic"),
        critic=CriticConfig(mode="cove", max_claims=3, retrieve_extra=True),
    )
    report = result["report"]
    assert report.validation_status == "passed"
    enabled = {modality for modality, on in (("text", text_on), ("graph", graph_on)) if on}
    assert set(report.reproducibility.enabled_modalities) == enabled
    assert {ref.modality for ref in report.evidence.values()} == enabled
    for ref in report.evidence.values():
        source = next((item for item in result["consensus_output"].evidence if item.evidence_id == ref.evidence_id), None)
        if source is not None:
            assert ref.source == source.source
            assert ref.excerpt == source.excerpt
        else:
            source = next(item for item in result["critic_output"].verification_evidence if item.evidence_id == ref.evidence_id)
            assert ref.source == source.source
        if ref.modality == "graph":
            assert ref.source["source_node"] == source.source["source_node"]
            assert ref.source["target_node"] == source.source["target_node"]
            assert ref.source["relation"] == source.source["relation"]
        assert len({(origin.stage, origin.specialist, origin.question_id) for origin in ref.origins}) == len(ref.origins)
    if enabled:
        assert any(origin.retrieved_for_verification for ref in report.evidence.values() for origin in ref.origins)


def test_report_does_not_change_requests_upstream_outputs_or_sanitized_metadata():
    requests = []

    def provider(request):
        requests.append((request.stage, request.prompt))
        return _fixture(request, "full", ROLES)

    settings = Settings(planner_model="gemini-fixture", api_key="unusable-fake-secret-marker")
    options = {"case_id": "case_002", "invoker": provider, "settings": settings,
               "consensus": ConsensusConfig(mode="adaptive"), "critic": CriticConfig(mode="refine", max_claims=3)}
    baseline = run_planner(CASES["case_002"], **options)
    before = requests.copy()
    requests.clear()
    result = run_planner(CASES["case_002"], report=True, **options)
    assert requests == before
    assert "report" not in baseline and "report" not in baseline["metadata"]
    for entry in ("planner_output", "specialist_outputs", "consensus_output", "critic_output", "errors"):
        assert result[entry] == baseline[entry]
    report = result["report"]
    assert report.case.original_text == CASES["case_002"]
    assert "unusable-fake-secret-marker" not in report.model_dump_json()
    encoded = json.dumps(result["metadata"])
    assert "unusable-fake-secret-marker" not in encoded
    assert CASES["case_002"] not in encoded and "Controlled Cardiology assessment" not in encoded
    assert result["metadata"]["attempt_count"] == baseline["metadata"]["attempt_count"]
    assert report.reproducibility.fingerprints["planner"]["prompt_sha256"]
    assert report.reproducibility.fingerprints["critic_compare"]["schema_sha256"]


@pytest.mark.parametrize("failure", ["critic", "refinement", "partial", "consensus", "specialists", "evidence"])
def test_assembly_failure_and_partial_outcomes_are_separate(failure, tmp_path):
    def provider(request):
        stage = request.stage
        if ((failure == "critic" and stage == "critic_answer")
                or (failure == "refinement" and stage == "critic_refine_1")
                or (failure == "consensus" and stage == "consensus")
                or (failure == "specialists" and stage in ROLES)):
            return ModelResponse({})
        response = _fixture(request, "full", ROLES)
        if failure == "partial" and stage == "critic_compare":
            return ModelResponse({"findings": response.payload["findings"][:1]})
        return response

    outcome = run_planner(
        CASES["case_002"], invoker=provider, report=True,
        consensus=ConsensusConfig(mode="single" if failure == "consensus" else "deterministic"),
        critic=CriticConfig(mode="cove" if failure in ("partial", "consensus") else "refine"),
        knowledge_graph=GraphConfig(tmp_path / "absent.sqlite") if failure == "evidence" else None,
    )
    report = outcome["report"]
    assert report.validation_status == "passed"
    if failure == "specialists":
        assert report.status == "failed_upstream" and report.source_reason == "no_successful_specialists"
        assert report.planner is not None and not report.hypothesis_ids
        return
    assert report.status == "degraded"
    assert report.safety.high_risk_concerns["Cardiology"] == outcome["specialist_outputs"]["Cardiology"].assessment
    if failure != "evidence":
        assert report.source == "consensus"
    if failure == "evidence":
        assert all(part.evidence_status["graph"] == "unavailable" for part in report.specialists if part.selected)
    if failure == "critic":
        assert report.critic.coverage.checked == 0 and report.execution.critic_status == "fallback"
    if failure == "refinement":
        assert report.critic.refinement_validation == "rejected" and report.critic.coverage.dispositions == 0
    if failure == "partial":
        assert report.critic.partial and 0 < report.critic.coverage.checked < report.critic.coverage.selected
    if failure == "consensus":
        assert report.consensus.status == "fallback" and report.consensus.method == "deterministic"


def test_contradiction_not_applicable_and_withdrawn_audit():
    def provider(request):
        stage = request.stage
        if stage in ROLES:
            return ModelResponse({
                "specialist": stage, "assessment": "Controlled observation.", "rationale": "Controlled fixture.",
                "risk_level": "LOW", "supporting_findings": ["No arm numbness"], "possible_conditions": [],
            })
        if stage == "critic_compare":
            payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
            return ModelResponse({"findings": [{
                "claim_id": item["claim"]["id"], "verdict": "contradicted" if index == 0 else "not_applicable",
                "rationale": "Controlled fixture", "action": "clinical_review",
                "case_statement_ids": [payload["case"][0]["id"]] if index == 0 else [],
            } for index, item in enumerate(payload["comparisons"])]})
        if stage == "critic_refine_1":
            payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
            return ModelResponse({"operations": [{"claim_id": item["claim"]["id"], "action": "withdraw"}
                                                 for item in payload["candidates"] if "withdraw" in item["allowed_actions"]]})
        return _fixture(request, "full", ROLES)

    result = run_planner(CASES["case_002"], invoker=provider, report=True,
                         consensus=ConsensusConfig(mode="deterministic"),
                         critic=CriticConfig(mode="refine", max_claims=2))
    report = result["report"]
    assert report.critic.coverage.verdict_counts == {"contradicted": 1, "not_applicable": 1}
    removed = next(entry for entry in report.claims.values() if not entry.active)
    assert removed.edit.operation.action == "withdraw" and not removed.original.protected
    assert removed.original.id not in report.hypothesis_ids
    before, after = render_markdown(report).split("## Withdrawn claims")
    assert removed.original.text not in before
    assert removed.original.text in after


@pytest.mark.parametrize("corruption", ["case", "hypothesis", "graph", "evidence", "claim", "risk", "recheck"])
def test_source_integrity_fails_closed_and_leaves_upstream_intact(corruption, monkeypatch, graph):
    def tamper(state, run, status):
        suspect = state.copy()
        suspect["consensus_output"] = original = state["consensus_output"].model_copy(deep=True)
        suspect["critic_output"] = critic = state["critic_output"].model_copy(deep=True)
        if corruption == "case":
            next(item for item in original.items if item.kind == "finding").text = "Fabricated patient finding."
        if corruption == "hypothesis":
            next(item for item in original.items if item.kind == "hypothesis").text = "Fabricated hypothesis."
        if corruption == "graph":
            edge = next(item.source for item in original.evidence if item.modality == "graph")
            edge["source_node"], edge["target_node"] = edge["target_node"], edge["source_node"]
        if corruption == "evidence":
            original.evidence[0].evidence_id = "ev-unknown"
        if corruption == "claim":
            critic.findings[0].claim_id = "claim-invalid"
        if corruption == "risk":
            original.safety_concerns.clear()
        if corruption == "recheck":
            critic.reviewed_consensus.edits[0].reverification = "reverified"
        return assemble_report(suspect, run, status)

    monkeypatch.setattr("app.report.workflow.assemble_report", tamper)
    result = run_planner(
        CASES["case_002"], report=True, invoker=lambda request: _fixture(request, "full", ROLES),
        knowledge_graph=graph, consensus=ConsensusConfig(mode="deterministic"),
        critic=CriticConfig(mode="refine", max_claims=2, max_provider_attempts=3),
    )
    report = result["report"]
    assert report.status == "validation_failed"
    assert report.validation_errors and report.source == "execution_only"
    assert not (report.hypothesis_ids or report.evidence or report.items)
    assert result["consensus_output"].safety_concerns and result["critic_output"].findings
    assert "Fabricated" not in report.model_dump_json()


def test_semantic_support_and_opposition_have_separate_backlinks():
    def provider(request):
        if request.stage != "critic_compare":
            return _fixture(request, "full", ROLES)
        payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
        findings = []
        for item in payload["comparisons"]:
            kind = item["claim"]["kind"]
            source = next(entry["id"] for entry in item["sources"] if entry["modality"] == "text")
            finding = {"claim_id": item["claim"]["id"], "verdict": "insufficient", "rationale": "Controlled fixture.",
                       "action": "clinical_review"}
            if kind in ("specialist_finding", "hypothesis"):
                finding["case_statement_ids"] = [payload["case"][0]["id"]]
                if kind == "hypothesis":
                    finding.update(verdict="partially_supported", supporting_evidence_ids=[source])
                else:
                    finding.update(verdict="contradicted", contradictory_evidence_ids=[source])
            findings.append(finding)
        return ModelResponse({"findings": findings})

    result = run_planner(CASES["case_002"], report=True, invoker=provider, retrieval=RetrievalConfig(top_k=2),
                         consensus=ConsensusConfig(mode="deterministic"), critic=CriticConfig(mode="cove"))
    report = result["report"]
    assert report.validation_status == "passed"
    assert any(ref.supporting_claim_ids or ref.opposing_claim_ids for ref in report.evidence.values())
    assert any(ref.supporting_claim_ids for ref in report.evidence.values())
    assert any(ref.opposing_claim_ids for ref in report.evidence.values())
    for ref in report.evidence.values():
        assert set(ref.supporting_claim_ids).isdisjoint(ref.opposing_claim_ids)
        for identifier in ref.supporting_claim_ids + ref.opposing_claim_ids:
            assert report.claims[identifier].finding.evidence_scope == "mixed"


def test_invalid_case_never_requests_a_provider():
    def provider(_):
        pytest.fail("The invalid case reached a provider.")

    result = run_planner(" ", report=True, invoker=provider,
                         consensus=ConsensusConfig(mode="deterministic"), critic=CriticConfig(mode="cove"))
    report = result["report"]
    assert report.status == "failed_upstream" and report.validation_status == "passed"
    assert report.case.original_text is None and report.planner is None
    assert report.execution.failure_codes == ["invalid_input"]
    assert not report.claims and not report.evidence
