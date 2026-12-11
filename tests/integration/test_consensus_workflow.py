import json
from pathlib import Path

import pytest
from google.genai.errors import ClientError

from app.config import Settings
from app.consensus.schemas import ConsensusConfig
from app.gemini import ModelResponse
from app.kg.context import GraphConfig
from app.kg.store import Dataset, build_graph
from app.main import load_sample_cases, run_planner
from app.rag.context import RetrievalConfig

pytestmark = pytest.mark.integration
CASES = {item["id"]: item["patient_case"] for item in load_sample_cases()}
GRAPH_DATA = Path(__file__).resolve().parents[2] / "data/graph"
EXPECTED = ("Cardiology", "Neurology")


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    artifact = tmp_path_factory.mktemp("phase4-graph") / "graph.sqlite"
    manifest = json.loads((GRAPH_DATA / "primekg-development-v2.1.json").read_text())
    build_graph(GRAPH_DATA / "primekg-development-v2.1.csv", artifact, Dataset(**manifest["dataset"]),
                aliases=GRAPH_DATA / "primekg-development-aliases.json")
    return GraphConfig(artifact)


def route(roles, *, complexity=None):
    if complexity is None:
        complexity = ("LOW", "MEDIUM", "HIGH")[min(len(roles), 3) - 1]
    return {
        "case_summary": "Synthetic case summary.", "complexity": complexity, "selected_specialists": list(roles),
        "specialist_tasks": [{"specialist": role, "tasks": ["Assess the reported observations."]} for role in roles],
        "routing_rationale": "Synthetic route.", "requires_multi_specialist": len(roles) > 1,
    }


def response(role, **updates):
    return {
        "specialist": role, "assessment": role + " original fixture.", "risk_level": "MODERATE",
        "possible_conditions": [role + " synthetic possibility"],
        "missing_information": ["Clarify symptom timing."], "rationale": "Test data.", **updates,
    }


def payload(request):
    return json.loads(request.prompt.split("Consensus data (JSON): ", 1)[1])


def synthesize(request):
    data = payload(request)
    original = data["hypothesis_context"][0]
    return {"hypotheses": [{
        "hypothesis_id": original["hypothesis_id"], "finding_ids": original["finding_ids"],
        "missing_ids": original["missing_ids"], "evidence": original["evidence"],
    }], "priority_missing_ids": original["missing_ids"]}


def reconsider(request, position="retain"):
    data = payload(request)
    return {"specialist": data["specialist"], "issue_id": data["issue"]["id"],
            "position": position, "focus_ids": [], "withdraw_ids": []}


@pytest.mark.parametrize("case_id,roles,status", [
    ("case_001", ("Pulmonology",), "passthrough"),
    ("case_002", EXPECTED, "complete"),
    ("case_003", ("Gastroenterology", "GeneralMedicine"), "complete"),
])
def test_all_synthetic_cases_and_specialist_roles_deterministic(case_id, roles, status):
    calls = []

    def provider(request):
        calls.append(request.stage)
        if request.stage == "planner":
            return ModelResponse(route(roles, complexity="HIGH" if case_id == "case_003" else None))
        return ModelResponse(response(request.stage))

    result = run_planner(CASES[case_id], invoker=provider, case_id=case_id,
                         consensus=ConsensusConfig(mode="deterministic"))
    output = result["consensus_output"]
    assert output.case_id == case_id
    assert set(output.successful_specialists) == set(result["specialist_outputs"]) == set(roles)
    assert output.status == status
    assert calls == ["planner", *roles]
    assert result["metadata"]["consensus"]["additional_requests"] == 0
    assert result["metadata"]["status"] == "complete"


def test_disabled_preserves_no_consensus_output_or_metadata():
    def provider(request):
        return ModelResponse(route(("Pulmonology",)) if request.stage == "planner" else response(request.stage))

    result = run_planner(CASES["case_001"], invoker=provider, consensus=ConsensusConfig())
    assert "consensus_output" not in result
    assert "consensus" not in result["metadata"]


@pytest.mark.parametrize("mode,graph_on,text_on", [
    ("none", False, False), ("text", False, True), ("graph", True, False), ("combined", True, True),
])
def test_single_pass_keeps_evidence_scopes_and_originals(graph, mode, graph_on, text_on):
    marker = "SYNTHETIC_NONPERSISTENT_PHASE4_MARKER"

    def provider(request):
        if request.stage == "planner":
            return ModelResponse(route(EXPECTED))
        if request.stage == "consensus":
            # Typed, copied IDs are the model's only ways of shaping the result.
            evidence = payload(request)["sources"]
            if text_on:
                assert any(item["modality"] == "text" and item["excerpt"] for item in evidence)
            if graph_on:
                assert any(item["modality"] == "graph" and item["source"]["relation"] for item in evidence)
            return ModelResponse(synthesize(request), usage={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7})
        references = []
        for label in ("References (JSON array): ", "Graph relationships (JSON array): "):
            if label in request.prompt:
                entries = json.loads(request.prompt.split(label, 1)[1].splitlines()[0])
                references.extend(entries[:1])
        output = response(request.stage, supporting_findings=["Fixture observation"], risk_level="HIGH")
        if references:
            output["evidence_supported_conditions"] = [{
                "statement": output["possible_conditions"][0],
                "evidence_ids": [entry["evidence_id"] for entry in references],
            }]
        return ModelResponse(output)

    result = run_planner(
        CASES["case_002"] + " " + marker, invoker=provider, consensus=ConsensusConfig(mode="single", context_bytes=40_000),
        retrieval=RetrievalConfig() if text_on else None, knowledge_graph=graph if graph_on else None,
    )
    output = result["consensus_output"]
    telemetry = result["metadata"]
    assert output.synthesis and output.method == "llm" and output.status == "complete", mode
    assert output.synthesis.hypotheses[0].evidence == output.hypothesis_context[0].evidence
    assert output.highest_reported_risk == "HIGH"
    assert telemetry["usage"]["total_tokens"] == 7
    assert telemetry["consensus"]["additional_requests"] == 1
    assert telemetry["consensus"]["validation_status"] == "accepted"
    assert len(telemetry["stages"]["consensus"]["prompt_sha256"]) == 64
    assert len(telemetry["stages"]["consensus"]["schema_sha256"]) == 64
    assert marker not in json.dumps(telemetry)


@pytest.mark.parametrize("failure", ["unknown_citation", "wrong_role", "unsupported_finding", "extra_field",
                                      "missing_shape", "timeout", "quota", "unavailable", "context"])
def test_invalid_or_unavailable_synthesis_falls_back_without_losing_safety(failure):
    calls = []

    def provider(request):
        if request.stage == "planner":
            return ModelResponse(route(EXPECTED))
        if request.stage != "consensus":
            return ModelResponse(response(request.stage, risk_level="HIGH", supporting_findings=["Original finding"]))
        calls.append(request.stage)
        if failure == "timeout":
            raise TimeoutError("Sensitive mocked exception.")
        if failure == "quota":
            raise ClientError(429, {"error": {"details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}],
            }]}})
        if failure == "unavailable":
            raise ClientError(503, {"error": {"status": "UNAVAILABLE"}})
        answer = synthesize(request)
        choice = answer["hypotheses"][0]
        if failure == "unknown_citation":
            choice["evidence"] = [{"evidence_id": "ev-" + "0" * 24, "specialist": "Cardiology"}]
        if failure == "wrong_role":
            choice["evidence"] = [{"evidence_id": "ev-" + "0" * 24, "specialist": "InventedRole"}]
        if failure == "unsupported_finding":
            choice["finding_ids"] = ["fabricated"]
        if failure == "extra_field":
            answer["findings"] = ["fabricated finding"]
        return ModelResponse({} if failure == "missing_shape" else answer)

    maximum = 256 if failure == "context" else 16_384
    result = run_planner(CASES["case_002"], invoker=provider,
                         consensus=ConsensusConfig(mode="single", context_bytes=maximum))
    output = result["consensus_output"]
    assert output.status == "fallback" and output.method == "deterministic"
    assert output.high_risk_specialists == list(EXPECTED)
    assert output.synthesis is None
    assert len(calls) == (0 if failure == "context" else 1)
    assert set(result["specialist_outputs"]) == set(EXPECTED)
    assert result["metadata"]["consensus"]["fallback"] is True


@pytest.mark.parametrize("success_count,status", [(0, "skipped"), (1, "passthrough"), (2, "complete")])
def test_partial_specialist_failures_only_aggregate_available_roles(success_count, status):
    roles = ("Cardiology", "Neurology", "GeneralMedicine")
    seen = []

    def provider(request):
        seen.append(request.stage)
        if request.stage == "planner":
            return ModelResponse(route(roles))
        if request.stage == "consensus":
            return ModelResponse(synthesize(request))
        if request.stage not in roles[:success_count]:
            return ModelResponse({})
        return ModelResponse(response(request.stage, supporting_findings=["Shared fixture"]))

    result = run_planner(CASES["case_003"], invoker=provider, consensus=ConsensusConfig(mode="single"))
    output = result["consensus_output"]
    assert output.status == status and output.partial
    assert output.successful_specialists == list(roles[:success_count])
    assert set(output.unavailable_specialists) == set(roles[success_count:])
    assert ("consensus" in seen) is (success_count >= 2)


@pytest.mark.parametrize("outcome", ["resolved", "unresolved", "invalid_withdrawal", "timeout"])
def test_adaptive_targets_only_involved_roles_and_preserves_originals(outcome):
    roles = (*EXPECTED, "GeneralMedicine")
    seen = []

    def provider(request):
        seen.append(request.stage)
        if request.stage == "planner":
            return ModelResponse(route(roles))
        if request.stage == "consensus":
            return ModelResponse(synthesize(request))
        if request.stage.startswith("debate_"):
            data = payload(request)
            if data["specialist"] == "Neurology":
                if outcome == "timeout":
                    raise TimeoutError("Sensitive synthetic transport detail.")
                if outcome in ("resolved", "invalid_withdrawal"):
                    owner = "Neurology" if outcome == "resolved" else "Cardiology"
                    finding = next(item["id"] for item in data["peer_items"]
                                   if item["contributions"][0]["specialist"] == owner)
                    return ModelResponse({**reconsider(request, "withdraw"), "withdraw_ids": [finding]})
            return ModelResponse(reconsider(request))
        findings = {"Cardiology": ["Arm numbness"], "Neurology": ["No arm numbness"],
                    "GeneralMedicine": ["Other observation"]}
        return ModelResponse(response(request.stage, supporting_findings=findings[request.stage]))

    result = run_planner(CASES["case_003"], invoker=provider, consensus=ConsensusConfig(mode="adaptive"))
    output = result["consensus_output"]
    assert seen[-3:] == ["debate_1_Cardiology", "debate_1_Neurology", "consensus"]
    assert output.method == "llm"
    assert result["specialist_outputs"]["Neurology"].supporting_findings == ["No arm numbness"]
    issue_id = output.debate_issue_id
    assert (issue_id not in output.unresolved_issue_ids) is (outcome == "resolved")
    conflict = next(issue for issue in output.issues if issue.id == issue_id)
    assert set(output.hypothesis_context[0].contradictory_ids) == set(conflict.item_ids)
    assert all(item.kind != "finding" or item.text for item in output.items)
    assert len(output.debate) == 2
    assert (output.debate[1].revision is None) is (outcome in ("invalid_withdrawal", "timeout"))
    assert result["metadata"]["consensus"]["additional_requests"] == 3


@pytest.mark.parametrize("scenario,options,terminal,expected_rounds,max_calls", [
    ("no_issue", {}, "no_material_issue", 0, 0),
    ("request_limit", {"max_debate_requests": 1}, "request_limit", 0, 0),
    ("round_limit", {"max_rounds": 2, "max_debate_requests": 4}, "round_limit", 2, 4),
    ("second_round_budget", {"max_rounds": 2, "max_debate_requests": 2}, "request_limit", 1, 2),
    ("retry_budget", {"max_debate_requests": 3}, "round_limit", 1, 3),
])
def test_adaptive_limits_include_actual_attempts(scenario, options, terminal, expected_rounds, max_calls, monkeypatch):
    monkeypatch.setattr("app.state.sleep", lambda _: None)
    debate_calls = []

    def provider(request):
        if request.stage == "planner":
            return ModelResponse(route(EXPECTED))
        if request.stage == "consensus":
            return ModelResponse(synthesize(request))
        if request.stage.startswith("debate_"):
            debate_calls.append(request.stage)
            if scenario == "retry_budget" and len(debate_calls) == 1:
                raise TimeoutError()
            return ModelResponse(reconsider(request))
        risk = "MODERATE" if scenario == "no_issue" else "HIGH" if request.stage == "Cardiology" else "LOW"
        return ModelResponse(response(request.stage, risk_level=risk))

    result = run_planner(CASES["case_002"], invoker=provider,
                         settings=Settings(planner_model="gemini-fixture", max_attempts=3),
                         consensus=ConsensusConfig(mode="adaptive", **options))
    output = result["consensus_output"]
    meta = result["metadata"]["consensus"]
    assert output.debate_reason == terminal
    assert meta["debate_rounds"] == expected_rounds
    assert len(debate_calls) == max_calls
    assert meta["additional_requests"] == len(debate_calls) + 1
    assert meta["retry_attempts"] == (1 if scenario == "retry_budget" else 0)


def test_consensus_phase_deadline_stops_remaining_debate_and_synthesis(monkeypatch):
    timestamp = 50.0
    monkeypatch.setattr("app.state.monotonic", lambda: timestamp)
    calls = []

    def provider(request):
        nonlocal timestamp
        calls.append(request.stage)
        if request.stage == "planner":
            return ModelResponse(route(EXPECTED))
        if request.stage.startswith("debate_"):
            assert request.timeout <= 1.0
            timestamp += 2
            raise TimeoutError()
        risk = "HIGH" if request.stage == "Cardiology" else "LOW"
        return ModelResponse(response(request.stage, risk_level=risk))

    result = run_planner(CASES["case_002"], invoker=provider,
                         consensus=ConsensusConfig(mode="adaptive", timeout_seconds=1))
    assert calls == ["planner", "Cardiology", "Neurology", "debate_1_Cardiology"]
    assert result["metadata"]["consensus"]["budget_status"] == "expired"
    assert result["consensus_output"].status == "fallback"
    assert not result["errors"]


def test_planner_failure_skips_consensus():
    result = run_planner(CASES["case_001"], invoker=lambda request: ModelResponse({}),
                         consensus=ConsensusConfig(mode="adaptive"))
    assert result["consensus_output"].reason == "planner_unavailable"
    assert result["metadata"]["consensus"]["additional_requests"] == 0
