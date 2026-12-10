import json
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from google.genai.errors import ClientError

from app.config import Settings
from app.gemini import ModelResponse
from app.main import load_sample_cases, run_planner

pytestmark = pytest.mark.integration
CASES = {case["id"]: case["patient_case"] for case in load_sample_cases()}
ORDER = ("Pulmonology", "Cardiology", "Neurology", "Gastroenterology", "GeneralMedicine")


def plan(complexity, selected):
    return {
        "case_summary": "Synthetic workflow summary.",
        "complexity": complexity,
        "selected_specialists": selected,
        "specialist_tasks": [
            {"specialist": role, "tasks": [f"Task designated only for {role}."]}
            for role in selected
        ],
        "routing_rationale": "Synthetic route fixture.",
        "requires_multi_specialist": len(selected) > 1,
    }


def assessment(specialist):
    return {
        "specialist": specialist,
        "assessment": "Synthetic workflow assessment.",
        "risk_level": "UNCERTAIN",
        "rationale": "Synthetic assessment fixture.",
    }


def mock_provider(route, **overrides):
    def invoke(request):
        if request.stage == "planner":
            return ModelResponse(route)
        payload = overrides.get(request.stage, assessment(request.stage))
        if isinstance(payload, Exception):
            raise payload
        return ModelResponse(payload)

    return Mock(side_effect=invoke)


def called_stages(provider):
    return [call.args[0].stage for call in provider.call_args_list]


@pytest.mark.parametrize("case_id,complexity,selected,aliases", [
    ("case_001", "LOW", ["Pulmonology"], {"Pulmonology": " Pulmonologist "}),
    ("case_002", "MEDIUM", ["Cardiology", "Neurology"], {"Neurology": "Neurologist"}),
    ("case_003", "HIGH", ["Cardiology", "Gastroenterology", "GeneralMedicine"],
     {"Gastroenterology": " Gastroenterologist ", "GeneralMedicine": "General Medicine"}),
    ("case_003", "HIGH", ["Cardiology", "Pulmonology", "Gastroenterology"], {}),
])
def test_sample_cases_run_selected_agents_in_graph_order(case_id, complexity, selected, aliases):
    provider = mock_provider(
        plan(complexity, selected),
        **{stage: assessment(alias) for stage, alias in aliases.items()},
    )
    execution_id = uuid4()
    result = run_planner(CASES[case_id], invoker=provider, execution_id=execution_id)
    expected = [role for role in ORDER if role in selected]

    assert called_stages(provider) == ["planner", *expected]
    assert list(result["specialist_outputs"]) == expected
    for call in provider.call_args_list[1:]:
        request = call.args[0]
        assert CASES[case_id] in request.prompt
        for role in selected:
            assert (f"Task designated only for {role}." in request.prompt) == (role == request.stage)
        assert result["specialist_outputs"][request.stage].specialist == request.stage
    metadata = result["metadata"]
    assert metadata["status"] == "complete"
    assert metadata["complexity"] == complexity
    assert metadata["selected_specialists"] == selected
    assert metadata["mode"] == "mocked"
    assert metadata["execution_id"] == str(execution_id)
    assert UUID(metadata["run_id"])
    assert metadata["attempt_count"] == len(expected) + 1
    assert metadata["retry_count"] == 0
    assert metadata["latency_seconds"] >= 0
    assert metadata["usage"]["total_tokens"] is None
    assert metadata["estimated_cost"] is None
    for role in set(ORDER) - set(selected):
        assert metadata["stages"][role]["reason"] == "not_selected"
        assert metadata["stages"][role]["attempt_count"] == 0
    assert result["errors"] == []


def test_partial_failure_preserves_earlier_and_later_assessments():
    route = plan("HIGH", ["Cardiology", "Gastroenterology", "GeneralMedicine"])
    provider = mock_provider(route, Gastroenterology=TimeoutError("synthetic private detail"))
    settings = Settings(planner_model="gemini-fixture", max_attempts=1)
    result = run_planner(CASES["case_003"], settings=settings, invoker=provider)

    assert called_stages(provider) == ["planner", "Cardiology", "Gastroenterology", "GeneralMedicine"]
    assert set(result["specialist_outputs"]) == {"Cardiology", "GeneralMedicine"}
    assert result["metadata"]["status"] == "partial"
    assert result["metadata"]["stages"]["Gastroenterology"]["reason"] == "timeout"
    assert result["errors"] == ["Gastroenterology: Gemini request timed out."]


def test_daily_quota_skips_same_model_and_keeps_successful_assessment():
    quota = ClientError(429, {"error": {"details": [{
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}],
    }]}})
    provider = mock_provider(
        plan("HIGH", ["Cardiology", "Gastroenterology", "GeneralMedicine"]),
        Gastroenterology=quota,
    )
    result = run_planner(CASES["case_003"], invoker=provider)
    assert called_stages(provider) == ["planner", "Cardiology", "Gastroenterology"]
    assert set(result["specialist_outputs"]) == {"Cardiology"}
    assert result["metadata"]["status"] == "partial"
    assert result["metadata"]["stages"]["GeneralMedicine"]["status"] == "skipped"
    assert result["metadata"]["stages"]["GeneralMedicine"]["reason"] == "quota_exhausted"
    assert len(result["errors"]) == 1


def test_all_selected_failures_return_failed_and_keep_plan():
    provider = mock_provider(
        plan("MEDIUM", ["Cardiology", "Neurology"]),
        Cardiology=ClientError(429, {"error": {"message": "fixture"}}),
        Neurology=ClientError(403, {"error": {"message": "fixture"}}),
    )
    result = run_planner(CASES["case_002"], invoker=provider)
    assert called_stages(provider) == ["planner", "Cardiology", "Neurology"]
    assert result["planner_output"] is not None
    assert result["specialist_outputs"] == {}
    assert result["metadata"]["status"] == "failed"
    assert result["metadata"]["stages"]["Cardiology"]["reason"] == "rate_limit"
    assert result["metadata"]["stages"]["Neurology"]["reason"] == "permission"
    assert len(result["errors"]) == 2


@pytest.mark.parametrize("invalid", [None, {}, "unstructured", 8, {"complexity": "INVALID"}])
def test_invalid_planner_output_stops_all_specialists(invalid):
    provider = mock_provider(invalid)
    result = run_planner(CASES["case_001"], invoker=provider)
    assert called_stages(provider) == ["planner"]
    assert result["planner_output"] is None
    assert result["metadata"]["status"] == "failed"
    assert result["metadata"]["stages"]["planner"]["reason"] == "validation"
    assert {result["metadata"]["stages"][role]["reason"] for role in ORDER} == {"planner_failed"}
    assert len(result["errors"]) == 1


def test_live_workflow_requires_typed_role_tasks_even_if_legacy_schema_accepts_it():
    legacy = plan("LOW", ["Pulmonology"])
    legacy.pop("specialist_tasks")
    legacy["reasoning_tasks"] = ["Legacy task"]
    provider = mock_provider(legacy)
    result = run_planner(CASES["case_001"], invoker=provider)
    assert called_stages(provider) == ["planner"]
    assert result["metadata"]["stages"]["planner"]["reason"] == "validation"


@pytest.mark.parametrize("output", [
    assessment("Cardiologist"),
    assessment("Gastro Specialist"),
    {**assessment("Gastroenterologist"), "risk_level": "INVALID"},
    None,
])
def test_invalid_specialist_results_never_enter_state(output):
    provider = mock_provider(plan("HIGH", ["Gastroenterology"]), Gastroenterology=output)
    result = run_planner(CASES["case_003"], invoker=provider)
    assert result["specialist_outputs"] == {}
    assert result["metadata"]["status"] == "failed"
    assert result["metadata"]["stages"]["Gastroenterology"]["reason"] == "validation"


@pytest.mark.parametrize("invalid", ["", " \n\t ", None, [], 42])
def test_invalid_patient_inputs_do_not_reach_configuration_or_provider(invalid, monkeypatch):
    monkeypatch.setattr("app.state.load_settings", Mock(side_effect=AssertionError("Unexpected configuration")))
    provider = Mock(side_effect=AssertionError("Unexpected provider"))
    result = run_planner(invalid, invoker=provider)
    provider.assert_not_called()
    assert result["metadata"]["status"] == "failed"
    assert result["metadata"]["stages"]["planner"]["reason"] == "invalid_input"
    assert result["metadata"]["attempt_count"] == 0
    assert len(result["errors"]) == 1


def test_missing_configuration_is_a_safe_failed_result(monkeypatch):
    from app.config import ConfigurationError

    monkeypatch.setattr(
        "app.state.load_settings",
        Mock(side_effect=ConfigurationError("Set GOOGLE_API_KEY or GEMINI_API_KEY.")),
    )
    result = run_planner(CASES["case_001"])
    assert result["metadata"]["stages"]["planner"]["reason"] == "configuration"
    assert result["metadata"]["status"] == "failed"
    assert result["metadata"]["attempt_count"] == 0
    assert "GOOGLE_API_KEY" in result["errors"][0]


def test_reproducibility_counts_and_private_error_payloads(caplog, capsys):
    sentinels = ("PRIVATE_CASE_SENTINEL", "PRIVATE_CREDENTIAL_SENTINEL")
    response = ModelResponse(plan("LOW", ["Pulmonology"]), usage={
        "input_tokens": 4, "output_tokens": 5, "total_tokens": 9,
        "input_token_details": {"cache_read": 1}, "output_token_details": {"reasoning": 2},
    }, revision="gemini-verified-mock-revision")
    provider = Mock(side_effect=[
        response, ClientError(401, {"error": {"message": " ".join(sentinels)}}),
    ])
    settings = Settings(planner_model="gemini-plan-fixture", specialist_model="gemini-role-fixture",
                        api_key=sentinels[1])
    result = run_planner(sentinels[0], settings=settings, invoker=provider)
    metadata = result["metadata"]
    planner = metadata["stages"]["planner"]
    specialist = metadata["stages"]["Pulmonology"]
    assert planner["model_id"] == "gemini-plan-fixture"
    assert planner["generation"]["temperature"] is None
    assert planner["generation"]["adapter_temperature"] == 0.7
    assert specialist["model_id"] == "gemini-role-fixture"
    assert specialist["generation"]["temperature"] == 0.0
    assert specialist["reason"] == "authentication"
    assert planner["attempts"][0]["model_revision"] == "gemini-verified-mock-revision"
    assert specialist["attempts"][0]["model_revision"] is None
    assert len(planner["prompt_sha256"]) == len(planner["schema_sha256"]) == 64
    assert metadata["attempts_with_usage"] == 1
    assert metadata["usage_coverage"]["total_tokens"] == 1
    assert metadata["usage"]["total_tokens"] == 9
    assert metadata["usage"]["reasoning_tokens"] == 2
    assert metadata["usage"]["cached_input_tokens"] == 1
    assert metadata["estimated_cost"] is None
    captured = capsys.readouterr()
    safe = json.dumps([metadata, result["errors"]]) + caplog.text + captured.out + captured.err
    assert all(sentinel not in safe for sentinel in sentinels)


def test_repeated_runs_build_distinct_metadata():
    provider = mock_provider(plan("LOW", ["Pulmonology"]))
    first = run_planner(CASES["case_001"], invoker=provider)["metadata"]
    second = run_planner(CASES["case_001"], invoker=provider)["metadata"]
    assert first["run_id"] != second["run_id"]
    assert first["stages"]["planner"]["prompt_sha256"] == second["stages"]["planner"]["prompt_sha256"]
    assert first["stages"]["planner"]["schema_sha256"] == second["stages"]["planner"]["schema_sha256"]
    assert first["attempt_count"] == second["attempt_count"] == 2


def test_workflow_deadline_keeps_outputs_and_reports_one_error(monkeypatch):
    clock = Mock(return_value=0.0)
    monkeypatch.setattr("app.state.monotonic", clock)

    def invoke(request):
        if request.stage == "planner":
            return ModelResponse(plan("HIGH", ["Cardiology", "Gastroenterology", "GeneralMedicine"]))
        assert request.stage == "Cardiology"
        clock.return_value = 2.0
        return ModelResponse(assessment("Cardiology"))

    provider = Mock(side_effect=invoke)
    settings = Settings(planner_model="gemini-fixture", run_budget=1)
    result = run_planner(CASES["case_003"], settings=settings, invoker=provider)
    assert called_stages(provider) == ["planner", "Cardiology"]
    assert list(result["specialist_outputs"]) == ["Cardiology"]
    assert result["metadata"]["status"] == "partial"
    assert result["metadata"]["stages"]["GeneralMedicine"]["reason"] == "deadline"
    assert result["errors"] == ["Workflow scheduling budget expired."]


def test_authentication_failure_blocks_other_selected_stages():
    provider = mock_provider(
        plan("MEDIUM", ["Cardiology", "Neurology"]),
        Cardiology=ClientError(401, {"error": {"message": "fixture"}}),
    )
    result = run_planner(CASES["case_002"], invoker=provider)
    assert called_stages(provider) == ["planner", "Cardiology"]
    assert result["metadata"]["stages"]["Neurology"]["reason"] == "authentication"
    assert len(result["errors"]) == 1
