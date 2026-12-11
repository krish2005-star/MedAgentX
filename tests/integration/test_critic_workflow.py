import json
from pathlib import Path

import pytest
from google.genai.errors import ClientError

from app.config import Settings
from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.kg.context import GraphConfig
from app.kg.store import Dataset, build_graph
from app.main import load_sample_cases, run_planner
from app.rag.context import RetrievalConfig

pytestmark = pytest.mark.integration
CASES = {item["id"]: item["patient_case"] for item in load_sample_cases()}
GRAPH_DATA = Path(__file__).resolve().parents[2] / "data" / "graph"
ROLES = ("Cardiology", "Neurology")
TASKS = {
    "Cardiology": "Consider chest pain and shortness of breath.",
    "Neurology": "Consider weakness, numbness and stroke.",
    "Pulmonology": "Consider cough and shortness of breath.",
    "Gastroenterology": "Consider abdominal discomfort and vomiting.",
    "GeneralMedicine": "Consider symptoms and general medical issues.",
}


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    path = tmp_path_factory.mktemp("phase5-graph") / "graph.sqlite"
    manifest = json.loads((GRAPH_DATA / "primekg-development-v2.1.json").read_text())
    build_graph(GRAPH_DATA / "primekg-development-v2.1.csv", path, Dataset(**manifest["dataset"]),
                aliases=GRAPH_DATA / "primekg-development-aliases.json")
    return GraphConfig(path)


def plan(roles):
    return {
        "case_summary": "Synthetic fixture.", "complexity": "LOW" if len(roles) == 1 else "HIGH",
        "selected_specialists": list(roles), "routing_rationale": "Fixture.",
        "requires_multi_specialist": len(roles) > 1,
        "specialist_tasks": [{"specialist": role, "tasks": [TASKS[role]]} for role in roles],
    }


def specialist(request, *, risks=False, hypotheses=True, findings=("Original observation",)):
    role = request.stage
    answer = {"specialist": role, "assessment": f"{role} fixture assessment.", "rationale": "Controlled input.",
              "risk_level": "HIGH" if risks and role == "Cardiology" else "LOW",
              "possible_conditions": [f"{role} proposed fixture hypothesis"] if hypotheses else [],
              "supporting_findings": list(findings), "missing_information": ["Clarify reported timing."]}
    for label in ("References (JSON array): ", "Graph relationships (JSON array): "):
        if label in request.prompt and hypotheses:
            sources = json.loads(request.prompt.split(label, 1)[1].splitlines()[0])
            if sources:
                answer.setdefault("evidence_supported_conditions", []).append({
                    "statement": answer["possible_conditions"][0], "evidence_ids": [sources[0]["evidence_id"]],
                })
    return ModelResponse(answer)


def body(request, marker="Critic data (JSON): "):
    return json.loads(request.prompt.split(marker, 1)[1])


def answer_questions(request):
    payload = body(request)
    return {"answers": [{
        "question_id": question["question_id"], "summary": "The scoped material is insufficient.",
        "evidence_ids": [], "case_statement_ids": [],
    } for question in payload["questions"]]}


def compare(request, verdict="insufficient"):
    payload = body(request)
    return {"findings": [{
        "claim_id": item["claim"]["id"], "verdict": verdict,
        "rationale": "Controlled fixture.", "action": "clinical_review",
        "case_statement_ids": [payload["case"][0]["id"]] if verdict == "contradicted" else [],
    } for item in payload["comparisons"]]}


def run(provider, config=None, *, case="case_002", consensus="deterministic", **options):
    return run_planner(CASES[case], case_id=case, invoker=provider, critic=config or CriticConfig(mode="cove"),
                       consensus=ConsensusConfig(mode=consensus), **options)


@pytest.mark.parametrize("case,roles", [
    ("case_001", ("Pulmonology",)),
    ("case_002", ROLES),
    ("case_003", ("Gastroenterology", "GeneralMedicine")),
])
def test_deterministic_critic_preserves_all_three_sample_cases_and_five_roles(case, roles):
    def provider(request):
        if request.stage == "planner":
            return ModelResponse(plan(roles))
        assert request.stage in roles
        return specialist(request)

    result = run(provider, CriticConfig(mode="deterministic"), case=case)
    output = result["critic_output"]
    assert output.status == "complete" and output.termination == "deterministic_only"
    assert output.case_id == case and output.original_consensus_ref
    assert output.claims and output.unchecked_claim_ids and not output.findings
    assert result["metadata"]["critic"]["provider_attempts"] == 0
    assert set(result["specialist_outputs"]) == set(roles)
    if len(roles) == 1:
        assert result["consensus_output"].status == "passthrough"


def test_disabled_and_missing_consensus_keep_existing_behavior():
    def provider(request):
        return ModelResponse(plan(ROLES)) if request.stage == "planner" else specialist(request)

    disabled = run(provider, CriticConfig())
    assert "critic_output" not in disabled and "critic" not in disabled["metadata"]
    skipped = run(provider, consensus="disabled")
    assert skipped["critic_output"].termination == "consensus_unavailable"
    assert skipped["metadata"]["critic"]["provider_attempts"] == 0


@pytest.mark.parametrize("text_on,graph_on", [(False, False), (True, False), (False, True), (True, True)])
def test_cove_uses_only_enabled_modalities_and_logically_separates_answering(graph, text_on, graph_on):
    seen = []
    marker = "UPSTREAM_SPECIALIST_CONCLUSION_FIXTURE"
    answer_payload = []

    def provider(request):
        seen.append(request.stage)
        if request.stage == "planner":
            return ModelResponse(plan(ROLES))
        if request.stage == "critic_answer":
            answer_payload.append(body(request))
            assert marker not in request.prompt
            assert all("claim_id" not in question for question in answer_payload[-1]["questions"])
            return ModelResponse(answer_questions(request))
        if request.stage == "critic_compare":
            assert marker in request.prompt
            return ModelResponse(compare(request), usage={"input_tokens": 4, "output_tokens": 3, "total_tokens": 7})
        return specialist(request, risks=True, findings=[marker])

    enabled = {modality for modality, is_enabled in (("text", text_on), ("graph", graph_on)) if is_enabled}
    result = run(provider, CriticConfig(mode="cove", retrieve_extra=True, max_retrieval_operations=3),
                 retrieval=RetrievalConfig() if text_on else None, knowledge_graph=graph if graph_on else None)
    output = result["critic_output"]
    meta = result["metadata"]
    assert seen[-2:] == ["critic_answer", "critic_compare"]
    assert output.findings and output.unchecked_claim_ids
    calls = meta["critic"]["verification_retrieval"]
    assert {call["modality"] for call in calls} == enabled
    assert len(calls) <= 3
    assert {source.modality for source in output.verification_evidence}.issubset(enabled)
    assert len({source.evidence_id for source in output.verification_evidence}) == len(output.verification_evidence)
    assert meta["critic"]["usage"]["total_tokens"] == 7
    assert meta["critic"]["provider_attempts"] == 2
    assert marker not in json.dumps(meta)
    assert len(meta["stages"]["critic_compare"]["prompt_sha256"]) == 64
    assert len(meta["stages"]["critic_compare"]["schema_sha256"]) == 64
    assert output.reviewed_consensus is None


@pytest.mark.parametrize("source", ["text", "graph"])
def test_missing_index_or_graph_is_recorded_without_erasing_upstream(source, tmp_path):
    def provider(request):
        if request.stage == "planner":
            return ModelResponse(plan(ROLES))
        if request.stage == "critic_answer":
            return ModelResponse(answer_questions(request))
        if request.stage == "critic_compare":
            return ModelResponse(compare(request))
        return specialist(request)

    args = {"retrieval": RetrievalConfig(index_path=tmp_path / "absent.json")} if source == "text" else {
        "knowledge_graph": GraphConfig(tmp_path / "absent.sqlite")
    }
    result = run(provider, CriticConfig(mode="cove", retrieve_extra=True, max_retrieval_operations=1), **args)
    output = result["critic_output"]
    assert set(result["specialist_outputs"]) == set(ROLES)
    assert output.status == "partial" and output.termination == "evidence_unavailable"
    assert result["metadata"]["critic"]["verification_retrieval"][0]["status"] == "unavailable"
    assert not output.verification_evidence


@pytest.mark.parametrize("failure,expected", [
    ("answer_shape", "invalid_answer"), ("unknown_question", "invalid_answer"),
    ("answer_source", "invalid_answer"), ("verdict_source", "invalid_verdict"),
    ("verdict_claim", "invalid_verdict"), ("verdict_confidence", "invalid_verdict"), ("timeout", "timeout"),
    ("unavailable", "transient_provider"), ("quota", "quota_exhausted"), ("context", "context_limit"),
    ("attempts", "attempt_limit"), ("scheduling", "deadline"), ("late_comparison", "deadline"),
])
def test_verification_failure_preserves_consensus(failure, expected, monkeypatch):
    time = 20.0
    monkeypatch.setattr("app.state.monotonic", lambda: time)

    def provider(request):
        nonlocal time
        if request.stage == "planner":
            return ModelResponse(plan(ROLES))
        if request.stage == "critic_answer":
            if failure == "timeout":
                raise TimeoutError("Sensitive fixture timeout.")
            if failure == "unavailable":
                raise ClientError(503, {"error": {"status": "UNAVAILABLE"}})
            if failure == "quota":
                raise ClientError(429, {"error": {"details": [{
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}],
                }]}})
            if failure == "scheduling":
                time += 60
            value = answer_questions(request)
            if failure == "answer_shape":
                return ModelResponse({})
            if failure == "unknown_question":
                value["answers"][0]["question_id"] = "forged"
            if failure == "answer_source":
                value["answers"][0]["evidence_ids"] = ["ev-unknown"]
            return ModelResponse(value)
        if request.stage == "critic_compare":
            value = compare(request)
            if failure == "late_comparison":
                time += 60
            if failure == "verdict_source":
                value["findings"][0]["supporting_evidence_ids"] = ["kg-unknown"]
            if failure == "verdict_claim":
                value["findings"][0]["claim_id"] = "foreign-claim"
            if failure == "verdict_confidence":
                value["findings"][0]["confidence"] = 0.99
            return ModelResponse(value)
        return specialist(request, risks=True)

    config = CriticConfig(mode="cove", context_bytes=256 if failure == "context" else 24_576,
                          max_provider_attempts=1 if failure == "attempts" else 4)
    result = run(provider, config)
    output = result["critic_output"]
    assert output.status == "fallback" and output.termination == expected
    assert output.preservation.high_risk_concerns == result["consensus_output"].safety_concerns
    assert not output.findings and output.unchecked_claim_ids
    if failure == "late_comparison":
        assert result["metadata"]["stages"]["critic_compare"]["result_discarded"] == "deadline"
    assert "Sensitive fixture" not in json.dumps(result["metadata"])
    assert set(result["specialist_outputs"]) == set(ROLES)


@pytest.mark.parametrize("outcome,termination", [
    ("valid", "refinement_completed"), ("invalid", "invalid_refinement"),
    ("invented", "invalid_refinement"), ("recheck_rejects", "post_validation_failed"),
    ("unreverified", "attempt_limit"), ("no_iterations", "iteration_limit"),
    ("two_iterations", "refinement_completed"), ("one_limit", "iteration_limit"),
])
def test_refinement_is_bounded_source_preserving_and_explicit(outcome, termination):
    calls = []

    def provider(request):
        calls.append(request.stage)
        if request.stage == "planner":
            return ModelResponse(plan(ROLES))
        if request.stage == "critic_answer":
            return ModelResponse(answer_questions(request))
        if request.stage == "critic_compare":
            return ModelResponse(compare(request))
        if request.stage.startswith("critic_refine_"):
            options = body(request)["candidates"]
            selected = options[:1] if outcome in ("two_iterations", "one_limit") else options
            operations = [{"claim_id": item["claim"]["id"], "action": "qualify"} for item in selected]
            if outcome == "invalid":
                operations[0]["action"] = "withdraw"
            if outcome == "invented":
                operations[0]["new_text"] = "New unsupported patient facts."
            return ModelResponse({"operations": operations})
        if request.stage.startswith("critic_recheck_"):
            accepted = [item["operation"]["claim_id"] for item in body(request)["edits"]]
            return ModelResponse({"accepted_claim_ids": [] if outcome == "recheck_rejects" else accepted})
        return specialist(request, risks=True)

    config = CriticConfig(mode="refine", max_iterations={"no_iterations": 0, "two_iterations": 2}.get(outcome, 1),
                          max_claims=2, max_provider_attempts={"unreverified": 3, "two_iterations": 6}.get(outcome, 4))
    result = run(provider, config)
    output = result["critic_output"]
    assert output.termination == termination
    assert output.findings
    assert output.preservation.high_risk_concerns == result["consensus_output"].safety_concerns
    assert output.preservation.missing_item_ids and output.preservation.unresolved_issue_ids
    assert result["metadata"]["critic"]["provider_attempts"] == sum(call.startswith("critic_") for call in calls)
    assert output.iterations <= config.max_iterations
    if outcome in ("invalid", "invented", "recheck_rejects", "no_iterations"):
        assert output.reviewed_consensus is None
    else:
        overlay = output.reviewed_consensus
        assert overlay.original_consensus_ref == output.original_consensus_ref
        assert overlay.preservation == output.preservation
        for edit in overlay.edits:
            assert edit.operation.action == "qualify"
            assert edit.reverification == ("not_reverified" if outcome == "unreverified" else "reverified")


def test_valid_withdrawal_is_an_overlay_on_unprotected_claim_only():
    def provider(request):
        if request.stage == "planner":
            return ModelResponse(plan(ROLES))
        if request.stage == "critic_answer":
            return ModelResponse(answer_questions(request))
        if request.stage == "critic_compare":
            return ModelResponse(compare(request, "contradicted"))
        if request.stage == "critic_refine_1":
            selected = body(request)["candidates"][0]
            assert "withdraw" in selected["allowed_actions"]
            return ModelResponse({"operations": [{"claim_id": selected["claim"]["id"], "action": "withdraw"}]})
        if request.stage == "critic_recheck_1":
            return ModelResponse({"accepted_claim_ids": [body(request)["edits"][0]["operation"]["claim_id"]]})
        return specialist(request, hypotheses=False, findings=["No arm numbness"])

    result = run(provider, CriticConfig(mode="refine", max_claims=1))
    output = result["critic_output"]
    assert output.reviewed_consensus.edits[0].operation.action == "withdraw"
    assert any(item.text == "No arm numbness" for item in result["consensus_output"].items)
    assert output.termination == "refinement_completed"


def test_attempt_budget_reserves_comparison_and_counts_retries(monkeypatch):
    monkeypatch.setattr("app.state.sleep", lambda _: None)
    attempts = []

    def provider(request):
        if request.stage == "planner":
            return ModelResponse(plan(ROLES))
        if request.stage.startswith("critic_"):
            attempts.append(request.stage)
            if len(attempts) == 1:
                raise TimeoutError()
            if request.stage == "critic_answer":
                return ModelResponse(answer_questions(request))
            return ModelResponse(compare(request))
        return specialist(request)

    result = run(provider, CriticConfig(mode="cove", max_provider_attempts=3, attempts_per_stage=2),
                 settings=Settings(planner_model="gemini-fixture", max_attempts=3))
    assert attempts == ["critic_answer", "critic_answer", "critic_compare"]
    assert result["metadata"]["critic"]["retry_attempts"] == 1


@pytest.mark.parametrize("consensus", ["single", "adaptive"])
@pytest.mark.parametrize("failure", ["none", "synthesis", "specialist"])
def test_critic_works_with_consensus_synthesis_and_fallback(consensus, failure):
    def provider(request):
        if request.stage == "planner":
            return ModelResponse(plan(ROLES))
        if request.stage == "consensus":
            if failure == "synthesis":
                return ModelResponse({})
            payload = body(request, "Consensus data (JSON): ")
            return ModelResponse({"hypotheses": [{"hypothesis_id": payload["hypothesis_context"][0]["hypothesis_id"]}]})
        if failure == "specialist" and request.stage == "Neurology":
            return ModelResponse({})
        return specialist(request)

    result = run(provider, CriticConfig(mode="deterministic"), consensus=consensus)
    assert result["critic_output"].termination == "deterministic_only"
    assert result["critic_output"].partial is (failure == "specialist")
    assert (result["consensus_output"].status == "fallback") is (failure == "synthesis")
    assert not any(item.level == "invalid" for item in result["critic_output"].structural_findings)


def test_no_successful_specialist_skips_critic():
    def provider(request):
        return ModelResponse(plan(ROLES) if request.stage == "planner" else {})

    result = run(provider)
    assert result["critic_output"].status == "skipped"
    assert result["critic_output"].termination == "no_successful_specialists"
    assert result["metadata"]["critic"]["provider_attempts"] == 0


def test_empty_retrieval_under_byte_limit_is_distinct_from_missing_index():
    def provider(request):
        if request.stage == "planner":
            return ModelResponse(plan(("Pulmonology",)))
        if request.stage == "critic_answer":
            assert all(not question["sources"] for question in body(request)["questions"])
            return ModelResponse(answer_questions(request))
        if request.stage == "critic_compare":
            return ModelResponse(compare(request))
        return specialist(request)

    result = run(provider, CriticConfig(mode="cove", retrieve_extra=True, max_retrieval_operations=1),
                 case="case_001", retrieval=RetrievalConfig(context_bytes=2))
    output = result["critic_output"]
    retrieval = result["metadata"]["critic"]["verification_retrieval"]
    assert len(retrieval) == 1 and retrieval[0]["status"] == "insufficient"
    assert output.termination == "evidence_unavailable"
    assert not output.verification_evidence


def test_structurally_corrupted_consensus_never_reaches_verifier(monkeypatch):
    from app.consensus.aggregate import aggregate

    def corrupt(data, mode):
        original = aggregate(data, mode)
        original.safety_concerns.clear()
        return original

    monkeypatch.setattr("app.consensus.workflow.aggregate", corrupt)

    def provider(request):
        if request.stage == "planner":
            return ModelResponse(plan(ROLES))
        assert request.stage in ROLES
        return specialist(request, risks=True)

    result = run(provider, CriticConfig(mode="refine"))
    output = result["critic_output"]
    assert output.status == "fallback" and output.termination == "structural_validation_failed"
    assert output.preservation.high_risk_concerns == {"Cardiology": "Cardiology fixture assessment."}
    assert not result["consensus_output"].safety_concerns
    assert result["metadata"]["critic"]["provider_attempts"] == 0
