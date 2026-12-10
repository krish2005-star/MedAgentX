import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.config import Settings
from app.gemini import ModelResponse
from app.kg.context import GraphConfig
from app.kg.store import Dataset, build_graph
from app.main import load_sample_cases, run_planner
from app.rag.context import RetrievalConfig
from app.schemas import EvidenceSpecialistOutput, SpecialistOutput

pytestmark = pytest.mark.integration
CASES = {case["id"]: case["patient_case"] for case in load_sample_cases()}
CORPUS = Path(__file__).resolve().parents[2] / "data" / "graph"
TEXT_MARKER = "References (JSON array): "
GRAPH_MARKER = "Graph relationships (JSON array): "
ASSIGNMENTS = {
    "Pulmonology": "Assess asthma, wheezing and cough.",
    "Cardiology": "Assess chest pain and heart attack symptoms.",
    "Neurology": "Assess thromboembolic stroke and transient ischemic attack.",
    "Gastroenterology": "Assess abdominal pain and gastroesophageal reflux.",
    "GeneralMedicine": "Assess ketotic hypoglycemia and low blood glucose.",
}


@pytest.fixture(scope="module")
def graph_config(tmp_path_factory):
    graph = tmp_path_factory.mktemp("primekg") / "graph.sqlite"
    manifest = json.loads((CORPUS / "primekg-development-v2.1.json").read_text())
    build_graph(CORPUS / "primekg-development-v2.1.csv", graph, Dataset(**manifest["dataset"]),
                aliases=CORPUS / "primekg-development-aliases.json")
    return GraphConfig(graph)


def planner(roles):
    return {
        "case_summary": "Synthetic case summary.",
        "complexity": "LOW" if len(roles) == 1 else "MEDIUM",
        "selected_specialists": roles,
        "specialist_tasks": [{"specialist": role, "tasks": [ASSIGNMENTS[role]]} for role in roles],
        "routing_rationale": "Synthetic routing rationale.",
        "requires_multi_specialist": len(roles) > 1,
    }


def block(prompt, marker):
    return json.loads(prompt.split(marker, 1)[1].splitlines()[0]) if marker in prompt else []


def assessment(role, cited=None):
    output = {
        "specialist": role,
        "assessment": "Synthetic assessment.",
        "risk_level": "UNCERTAIN",
        "rationale": "Synthetic rationale.",
    }
    if cited:
        output["evidence_supported_findings"] = [{"statement": "Fixture claim.", "evidence_ids": cited}]
    return output


@pytest.mark.parametrize("case_id,roles", [
    ("case_001", ["Pulmonology"]),
    ("case_002", ["Cardiology", "Neurology"]),
    ("case_003", ["Gastroenterology", "GeneralMedicine"]),
])
def test_combined_workflow_for_every_synthetic_case_and_specialist(case_id, roles, graph_config, caplog, capsys):
    received = []
    sentinel = "SYNTHETIC_CASE_PRIVACY_MARKER"

    def invoke(request):
        received.append(request.stage)
        if request.stage == "planner":
            assert TEXT_MARKER not in request.prompt and GRAPH_MARKER not in request.prompt
            summary = planner(roles)
            if case_id == "case_003":
                summary["complexity"] = "HIGH"
            return ModelResponse(summary)
        assert request.schema is EvidenceSpecialistOutput
        assert ASSIGNMENTS[request.stage] in request.prompt
        assert all(task not in request.prompt for other, task in ASSIGNMENTS.items() if other != request.stage)
        text = block(request.prompt, TEXT_MARKER)
        graph = block(request.prompt, GRAPH_MARKER)
        assert text and graph
        assert graph[0]["dataset"]["kind"] == "actual"
        assert "untrusted reference data" in request.prompt
        identity = "Gastroenterologist" if request.stage == "Gastroenterology" else request.stage
        return ModelResponse(assessment(identity, [text[0]["evidence_id"], graph[0]["evidence_id"]]),
                             usage={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3})

    result = run_planner(CASES[case_id] + " " + sentinel, invoker=invoke, retrieval=RetrievalConfig(),
                         knowledge_graph=graph_config)
    assert received == ["planner", *roles]
    assert list(result["specialist_outputs"]) == roles
    meta = result["metadata"]
    assert meta["status"] == "complete" and not result["errors"]
    assert meta["usage"]["total_tokens"] == 3 * len(roles)
    assert meta["knowledge_graph"]["provenance"]["edge_count"] == 31
    assert meta["knowledge_graph"]["provenance"]["node_count"] == 34
    for role in roles:
        graph = meta["knowledge_graph"]["specialists"][role]
        text = meta["retrieval"]["specialists"][role]
        assert graph["citation_status"] == text["citation_status"] == "valid_ids"
        assert graph["cited_evidence_ids"][0].startswith("kg-")
        assert text["cited_evidence_ids"][0].startswith("ev-")
        assert graph["context_bytes"] <= graph_config.context_bytes
        assert text["context_bytes"] <= RetrievalConfig.context_bytes
        assert meta["evidence_availability"][role] == {"status": "available", "text": "available", "graph": "available"}
        assert result["specialist_outputs"][role].specialist == role
        assert len(meta["stages"][role]["prompt_sha256"]) == len(meta["stages"][role]["schema_sha256"]) == 64
    captured = capsys.readouterr()
    assert sentinel not in json.dumps(meta) + caplog.text + captured.out + captured.err


@pytest.mark.parametrize("text,graph", [(False, False), (True, False), (False, True), (True, True)])
def test_retrieval_modes_are_independent(text, graph, graph_config):
    def invoke(request):
        if request.stage == "planner":
            return ModelResponse(planner(["Pulmonology"]))
        assert (TEXT_MARKER in request.prompt) is text
        assert (GRAPH_MARKER in request.prompt) is graph
        assert request.schema is (EvidenceSpecialistOutput if text or graph else SpecialistOutput)
        evidence = block(request.prompt, TEXT_MARKER) + block(request.prompt, GRAPH_MARKER)
        return ModelResponse(assessment(request.stage, [entry["evidence_id"] for entry in evidence]))

    result = run_planner(CASES["case_001"], invoker=invoke, retrieval=RetrievalConfig(mode="sparse") if text else None,
                         knowledge_graph=graph_config if graph else None)
    assert result["metadata"]["status"] == "complete"
    assert ("retrieval" in result["metadata"]) is text
    assert ("knowledge_graph" in result["metadata"]) is graph


@pytest.mark.parametrize("text_failure,graph_failure,outcome", [
    (True, False, "degraded"), (False, True, "degraded"), (True, True, "evidence_free"),
])
def test_partial_or_total_retrieval_failure_stays_explicit(text_failure, graph_failure, outcome, graph_config, tmp_path):
    graph = replace(graph_config, artifact_path=tmp_path / "missing-graph") if graph_failure else graph_config
    rag = RetrievalConfig(index_path=tmp_path / "missing-index" if text_failure else None)

    def invoke(request):
        if request.stage == "planner":
            return ModelResponse(planner(["Pulmonology"]))
        text = block(request.prompt, TEXT_MARKER)
        edges = block(request.prompt, GRAPH_MARKER)
        assert bool(text) is not text_failure
        assert bool(edges) is not graph_failure
        return ModelResponse(assessment(request.stage, [entry["evidence_id"] for entry in text + edges]))

    result = run_planner(CASES["case_001"], invoker=invoke, retrieval=rag, knowledge_graph=graph)
    meta = result["metadata"]
    assert meta["status"] == "complete"
    assert meta["attempt_count"] == 2
    assert meta["evidence_availability"]["Pulmonology"]["status"] == outcome
    assert (meta["retrieval"]["specialists"]["Pulmonology"]["reason"] == "index_missing") is text_failure
    assert (meta["knowledge_graph"]["specialists"]["Pulmonology"]["reason"] == "graph_missing") is graph_failure
    limitation_text = " ".join(result["specialist_outputs"]["Pulmonology"].limitations)
    assert ("No usable text evidence" in limitation_text) is text_failure
    assert ("No usable graph evidence" in limitation_text) is graph_failure


@pytest.mark.parametrize("placement", ["claim", "free_text", "cross_specialist"])
def test_unsafe_graph_citation_is_rejected_without_retry(graph_config, placement):
    earlier_id = None
    calls = []

    def invoke(request):
        nonlocal earlier_id
        calls.append(request.stage)
        if request.stage == "planner":
            return ModelResponse(planner(["Cardiology", "Neurology"]))
        graph = block(request.prompt, GRAPH_MARKER)
        if request.stage == "Cardiology":
            earlier_id = next(edge["evidence_id"] for edge in graph if edge["target_node"]["name"] == "Chest pain")
            return ModelResponse(assessment(request.stage, [earlier_id]))
        token = earlier_id if placement == "cross_specialist" else "kg-" + "0" * 24
        assert token not in {edge["evidence_id"] for edge in graph}
        if placement == "free_text":
            payload = assessment(request.stage)
            payload["assessment"] += " " + token
        else:
            payload = assessment(request.stage, [token])
        return ModelResponse(payload)

    result = run_planner(CASES["case_002"], invoker=invoke, knowledge_graph=graph_config,
                         settings=Settings(planner_model="gemini-offline-fixture", max_attempts=2))
    assert calls == ["planner", "Cardiology", "Neurology"]
    assert list(result["specialist_outputs"]) == ["Cardiology"]
    assert result["metadata"]["status"] == "partial"
    assert result["metadata"]["knowledge_graph"]["specialists"]["Neurology"]["citation_status"] == "invalid_citation"
    assert result["metadata"]["stages"]["Neurology"]["attempt_count"] == 1


def test_retry_uses_same_graph_context(graph_config, monkeypatch):
    requests = []

    def invoke(request):
        if request.stage == "planner":
            return ModelResponse(planner(["Pulmonology"]))
        requests.append(request)
        if len(requests) == 1:
            raise TimeoutError("Synthetic offline transport timeout.")
        graph = block(request.prompt, GRAPH_MARKER)
        return ModelResponse(assessment(request.stage, [graph[0]["evidence_id"]]))

    monkeypatch.setattr("app.state.sleep", lambda _: None)
    result = run_planner(CASES["case_001"], invoker=invoke, knowledge_graph=graph_config,
                         settings=Settings(planner_model="gemini-offline-fixture", max_attempts=2))
    assert result["metadata"]["status"] == "complete"
    assert result["metadata"]["retry_count"] == 1
    assert len(requests) == 2 and requests[0].prompt == requests[1].prompt


def test_graph_not_loaded_after_planner_failure(graph_config, monkeypatch):
    def forbidden(*_):
        pytest.fail("Graph loaded after planner failure.")

    monkeypatch.setattr("app.kg.context.GraphStore", forbidden)
    result = run_planner(CASES["case_001"], invoker=lambda _: ModelResponse({}), knowledge_graph=graph_config)
    assert result["metadata"]["status"] == "failed"
    assert result["metadata"]["knowledge_graph"]["specialists"] == {}
