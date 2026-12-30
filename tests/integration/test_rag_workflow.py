import json
from unittest.mock import Mock

import pytest

from app.gemini import ModelResponse
from app.main import load_sample_cases, run_planner
from app.rag.context import RetrievalConfig
from app.schemas import EvidenceSpecialistOutput, RoutedPlannerOutput, SpecialistOutput

pytestmark = pytest.mark.integration
CASES = {case["id"]: case["patient_case"] for case in load_sample_cases()}
TASKS = {
    "Pulmonology": "Assess wheezing and asthma.",
    "Cardiology": "Assess chest pressure and heart attack symptoms.",
    "Neurology": "Assess weakness and transient ischemic attack.",
    "Gastroenterology": "Assess acid reflux and regurgitation.",
    "GeneralMedicine": "Assess hypoglycemia and low blood glucose.",
}
REFERENCE_MARKER = "References (JSON array): "
PATIENT_SENTINEL = "SYNTHETIC_NONPERSISTENT_CASE_MARKER"


def routing_plan(complexity, selected):
    return {
        "case_summary": "Synthetic case summary.",
        "complexity": complexity,
        "selected_specialists": selected,
        "specialist_tasks": [{"specialist": role, "tasks": [TASKS[role]]} for role in selected],
        "routing_rationale": "Synthetic routing rationale.",
        "requires_multi_specialist": len(selected) > 1,
    }


def assessment(role):
    return {
        "specialist": role,
        "assessment": "Synthetic assessment.",
        "risk_level": "UNCERTAIN",
        "rationale": "Synthetic rationale.",
    }


def references(request):
    return json.loads(request.prompt.split(REFERENCE_MARKER, 1)[1])


@pytest.mark.parametrize("case_id,complexity,roles", [
    ("case_001", "LOW", ["Pulmonology"]),
    ("case_002", "MEDIUM", ["Cardiology", "Neurology"]),
    ("case_003", "HIGH", ["Gastroenterology", "GeneralMedicine"]),
])
def test_rag_workflow_links_claims_for_selected_specialists_only(case_id, complexity, roles, capsys, caplog):
    received = {}

    def invoke(request):
        if request.stage == "planner":
            assert request.schema is RoutedPlannerOutput
            assert REFERENCE_MARKER not in request.prompt
            return ModelResponse(routing_plan(complexity, roles))
        assert request.schema is EvidenceSpecialistOutput
        assert request.stage in roles
        assert "untrusted evidence data" in request.prompt
        for role, task in TASKS.items():
            assert (task in request.prompt) == (role == request.stage)
        evidence = references(request)
        assert evidence
        received[request.stage] = evidence
        alias = "Gastroenterologist" if request.stage == "Gastroenterology" else request.stage
        claim = {"statement": "Synthetic claim.", "evidence_ids": [evidence[0]["evidence_id"]]}
        return ModelResponse({
            **assessment(alias),
            "evidence_supported_conditions": [claim],
            "evidence_supported_findings": [claim],
        }, usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    case = CASES[case_id] + " " + PATIENT_SENTINEL
    result = run_planner(case, invoker=invoke, retrieval=RetrievalConfig())
    metadata = result["metadata"]
    retrieval = metadata["retrieval"]

    assert result["errors"] == []
    assert metadata["status"] == "complete"
    assert metadata["mode"] == "mocked"
    assert metadata["attempt_count"] == len(roles) + 1
    assert metadata["usage"]["total_tokens"] == 2 * len(roles)
    assert set(received) == set(retrieval["specialists"]) == set(result["specialist_outputs"]) == set(roles)
    assert retrieval["mode"] == "hybrid"
    assert retrieval["provenance"]["corpus_version"] == "medagentx-development-v1"
    assert len(retrieval["provenance"]["document_hashes"]) == 9
    assert retrieval["provenance"]["embedding_revision"] == "v1"
    for role, evidence in received.items():
        stage = retrieval["specialists"][role]
        output = result["specialist_outputs"][role]
        assert output.specialist == role
        assert output.evidence_supported_conditions[0].statement == "Synthetic claim."
        assert output.evidence_supported_findings[0].evidence_ids == [evidence[0]["evidence_id"]]
        assert stage["status"] == "available" and stage["citation_status"] == "valid_ids"
        assert stage["cited_evidence_ids"] == [evidence[0]["evidence_id"]]
        assert stage["retrieved_evidence_ids"] == [entry["evidence_id"] for entry in evidence]
        assert set(stage["retrieved_evidence_ids"]) <= set(stage["candidate_evidence_ids"])
        assert stage["sources"][0]["url"] == evidence[0]["url"]
        assert stage["sources"][0]["document_sha256"]
        assert "excerpt" not in stage["sources"][0]
        assert stage["context_bytes"] <= retrieval["context_byte_limit"]
        assert stage["latency_seconds"] >= 0
        assert len(metadata["stages"][role]["prompt_sha256"]) == 64
        assert len(metadata["stages"][role]["schema_sha256"]) == 64
    captured = capsys.readouterr()
    assert PATIENT_SENTINEL not in json.dumps(metadata) + caplog.text + captured.out + captured.err


@pytest.mark.parametrize("placement", ["structured", "free_text"])
def test_foreign_citation_rejected_without_retry_or_discarding_valid_assessment(placement):
    first_citation = None
    route = routing_plan("MEDIUM", ["Cardiology", "Neurology"])
    called = []

    def invoke(request):
        nonlocal first_citation
        called.append(request.stage)
        if request.stage == "planner":
            return ModelResponse(route)
        payload = assessment(request.stage)
        available = [entry["evidence_id"] for entry in references(request)]
        if request.stage == "Cardiology":
            first_citation = available[0]
            payload["evidence_supported_findings"] = [{"statement": "Fixture.", "evidence_ids": [first_citation]}]
        else:
            assert first_citation is not None and first_citation not in available
            if placement == "structured":
                payload["evidence_supported_conditions"] = [{"statement": "Fixture.", "evidence_ids": [first_citation]}]
            else:
                payload["assessment"] += " " + first_citation
        return ModelResponse(payload)

    result = run_planner(CASES["case_002"], invoker=invoke, retrieval=RetrievalConfig())
    assert called == ["planner", "Cardiology", "Neurology"]
    assert list(result["specialist_outputs"]) == ["Cardiology"]
    assert result["metadata"]["status"] == "partial"
    assert result["metadata"]["stages"]["Neurology"]["reason"] == "validation"
    assert result["metadata"]["retrieval"]["specialists"]["Neurology"]["citation_status"] == "invalid_citation"
    assert first_citation not in " ".join(result["errors"])


def test_retrieved_evidence_is_preserved_as_unassessed_when_specialist_output_is_rejected():
    def invoke(request):
        if request.stage == "planner":
            return ModelResponse(routing_plan("LOW", ["Pulmonology"]))
        return ModelResponse({**assessment(request.stage), "unexpected_field": "invalid synthetic response"})

    result = run_planner(CASES["case_001"], invoker=invoke, retrieval=RetrievalConfig(), report=True)
    report = result["report"]
    assert result["metadata"]["stages"]["Pulmonology"]["reason"] == "validation"
    assert report.status == "failed_upstream" and report.evidence
    assert all(item.specialist_claim_ids == [] and item.supporting_claim_ids == []
               and item.opposing_claim_ids == [] for item in report.evidence.values())
    assert all({origin.stage for origin in item.origins} == {"retrieval"} for item in report.evidence.values())


@pytest.mark.parametrize("failure,expected_status,expected_reason", [
    ("missing", "unavailable", "corpus_missing"),
    ("empty", "insufficient", "no_relevant_evidence"),
    ("too_small", "insufficient", "context_limit"),
])
def test_specialist_fallback_is_explicit(failure, expected_status, expected_reason, tmp_path):
    options = {"mode": "sparse"}
    if failure == "missing":
        options["corpus_path"] = tmp_path / "missing"
    if failure == "too_small":
        options["context_bytes"] = 2

    def invoke(request):
        if request.stage == "planner":
            output = routing_plan("LOW", ["Pulmonology"])
            if failure == "empty":
                output["specialist_tasks"][0]["tasks"] = ["zzzzz"]
            return ModelResponse(output)
        assert references(request) == []
        assert f"Retrieval status: {expected_status}" in request.prompt
        return ModelResponse(assessment(request.stage))

    case = "zzzzzzzz" if failure == "empty" else CASES["case_001"]
    result = run_planner(case, invoker=invoke, retrieval=RetrievalConfig(**options))
    output = result["specialist_outputs"]["Pulmonology"]
    stage = result["metadata"]["retrieval"]["specialists"]["Pulmonology"]
    assert result["metadata"]["status"] == "complete"
    assert (stage["status"], stage["reason"]) == (expected_status, expected_reason)
    assert stage["citation_status"] == "no_citations"
    assert output.evidence_supported_conditions == output.evidence_supported_findings == []
    assert "No usable evidence was retrieved for this assessment." in output.limitations


def test_rag_disabled_uses_existing_model_prompts_and_schema(monkeypatch):
    def invoke(request):
        assert REFERENCE_MARKER not in request.prompt
        if request.stage == "planner":
            return ModelResponse(routing_plan("LOW", ["Pulmonology"]))
        assert request.schema is SpecialistOutput
        return ModelResponse(assessment(request.stage))

    never_index = Mock(side_effect=AssertionError("Baseline accessed the corpus"))
    monkeypatch.setattr("app.rag.context.load_corpus", never_index)
    result = run_planner(CASES["case_001"], invoker=invoke)
    never_index.assert_not_called()
    assert result["metadata"]["status"] == "complete"
    assert "retrieval" not in result["metadata"]


def test_rag_does_not_load_evidence_after_failed_planner(monkeypatch):
    never_index = Mock(side_effect=AssertionError("Failed plan accessed the corpus"))
    monkeypatch.setattr("app.rag.context.load_corpus", never_index)
    provider = Mock(return_value=ModelResponse({}))
    result = run_planner(CASES["case_001"], invoker=provider, retrieval=RetrievalConfig())
    never_index.assert_not_called()
    provider.assert_called_once()
    assert result["metadata"]["status"] == "failed"
    assert result["metadata"]["retrieval"]["specialists"] == {}
