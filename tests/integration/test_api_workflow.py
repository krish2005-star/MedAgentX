import json
from threading import Event
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from google.genai.errors import ClientError

from app.api.config import ApiSettings
from app.api.main import create_app
from app.config import ConfigurationError, Settings
from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.main import run_planner
from app.rag.context import RetrievalConfig
from app.registry import SPECIALIST_REGISTRY
from app.report.assembly import assemble_report
from app.report.demo import SYNTHETIC_ROUTES, synthetic_invoker
from app.report.render import render_markdown
from app.report.schemas import ClinicalReport

pytestmark = pytest.mark.integration
RUNS = "/api/v1/runs"
CASE = {"sample_case_id": "case_002"}


def _client(settings=None, **options):
    return TestClient(create_app(settings, **options), base_url="http://127.0.0.1:8000")


@pytest.fixture
def client():
    with _client(ApiSettings()) as instance:
        yield instance


def _submit(client, body):
    response = client.post(RUNS, json=body)
    assert response.status_code == 202, response.text
    receipt = response.json()
    assert receipt["state"] == "queued" and receipt["report_available"] is False
    assert not receipt["started_at"] and not receipt["workflow"]
    assert response.headers["location"] == f"{RUNS}/{receipt['run_id']}"
    assert response.headers["cache-control"] == "no-store"
    return response.headers["location"]


def _complete(client, location):
    run_id = UUID(location.rsplit("/", 1)[1])
    manager = client.app.state.manager
    with manager._condition:
        assert manager._condition.wait_for(
            lambda: manager.status(run_id).state in ("completed", "failed"), timeout=8
        )
    response = client.get(location)
    assert response.status_code == 200
    return response.json()


def _assert_error(response, status, code):
    assert response.status_code == status, response.text
    error = response.json()
    assert error["code"] == code and error["message"]
    assert error["request_id"] == response.headers["x-request-id"]
    assert response.headers["cache-control"] == "no-store"


def test_lifespan_discovery_and_openapi_without_provider(monkeypatch):
    def blocked(*_args, **_kwargs):
        pytest.fail("Startup or discovery attempted provider access.")

    monkeypatch.setattr("app.state.GeminiTransport", blocked)
    monkeypatch.setattr("app.api.workflow.load_settings", blocked)
    with _client(ApiSettings()) as client:
        assert client.get("/health/live").json() == {"status": "alive"}
        readiness = client.get("/health/ready").json()
        assert readiness == {
            "ready": True, "api_configuration": "valid", "workflow": "available", "dependencies": "available",
            "text_dependency": "available", "mock": "ready", "live": "disabled",
            "artifacts": {"text": "available", "graph": "available"},
        }
        caps = client.get("/api/v1/capabilities").json()
        assert caps["execution_modes"] == ["mock"]
        assert caps["retrieval_modes"] == ["none", "text", "graph", "combined"]
        assert caps["consensus_modes"] == ["disabled", "deterministic", "single", "adaptive"]
        assert caps["critic_modes"] == ["disabled", "deterministic", "cove", "refine"]
        assert caps["critic_requires_consensus"] and caps["mock_requires_synthetic_case"]
        roles = client.get("/api/v1/specialists").json()
        assert roles == caps["specialists"] and {role["id"] for role in roles} == SPECIALIST_REGISTRY.keys()
        samples = client.get("/api/v1/sample-cases")
        assert samples.headers["cache-control"] == "no-store"
        assert {row["id"] for row in samples.json()} == SYNTHETIC_ROUTES.keys()
        assert all(row["synthetic"] for row in samples.json())
        spec = client.get("/openapi.json").json()
        assert len(spec["paths"]) == 18
        assert "/api/v1/patient-assessments" in spec["paths"]
        assert "/api/v1/patient-assessments/local" in spec["paths"]
        assert "application/pdf" in spec["paths"][RUNS + "/{run_id}/patient-report/pdf"]["get"]["responses"]["200"]["content"]
        assert "ClinicalReport" in spec["components"]["schemas"]
        assert "ApiError" in spec["components"]["schemas"] and "RunStatus" in spec["components"]["schemas"]
        post = spec["paths"][RUNS]["post"]
        assert post["requestBody"]["content"]["application/json"]["examples"]["synthetic"]
        assert "429" in post["responses"] and "202" in post["responses"]
        assert spec["paths"][RUNS + "/{run_id}/report/markdown"]["get"]["responses"]["200"]["content"].keys() == {
            "text/markdown"
        }
        docs = client.get("/docs")
        assert docs.status_code == 200 and "/openapi.json" in docs.text and "<script" not in docs.text
        home = client.get("/", follow_redirects=False)
        assert home.status_code == 307 and home.headers["location"] == "/docs"
        assert client.get("/").text == docs.text
        manager = client.app.state.manager
    assert all(not worker.is_alive() for worker in manager._workers)


@pytest.mark.parametrize("kind", ["text", "graph"])
def test_optional_artifact_absence_and_unsupported_submission(kind, tmp_path):
    params = {("text_corpus_path" if kind == "text" else "graph_artifact_path"): tmp_path / "private-missing-file"}
    with _client(ApiSettings(**params)) as client:
        readiness = client.get("/health/ready")
        assert readiness.status_code == 200 and readiness.json()["artifacts"][kind] == "unavailable"
        assert "private-missing-file" not in readiness.text
        caps = client.get("/api/v1/capabilities").json()
        assert "combined" not in caps["retrieval_modes"] and kind not in caps["retrieval_modes"]
        assert [row["profile"] for row in caps["profiles"]] == ["basic"]
        response = client.post(RUNS, json={**CASE, "retrieval": kind})
        _assert_error(response, 503, f"{kind}_artifact_unavailable")
        assert "private-missing-file" not in response.text
        assert _complete(client, _submit(client, CASE))["report_status"] == "complete"


def test_invalid_api_and_missing_mock_configuration(monkeypatch):
    monkeypatch.setenv("MEDAGENTX_API_MAX_QUEUED_RUNS", "-1")
    with _client() as client:
        _assert_error(client.post(RUNS, json=CASE), 503, "api_misconfigured")
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 503 and ready.json()["api_configuration"] == "invalid"
    monkeypatch.setattr("app.api.workflow.load_sample_cases", lambda: [])
    with _client(ApiSettings()) as client:
        assert client.get("/health/ready").status_code == 503
        assert client.get("/api/v1/sample-cases").json() == []
        _assert_error(client.post(RUNS, json=CASE), 503, "samples_unavailable")


@pytest.mark.parametrize("body,code", [
    ({}, "invalid_case_selection"),
    ({"patient_case": ""}, "invalid_request"),
    ({"patient_case": " \t\n"}, "invalid_case"),
    ({"patient_case": 11}, "invalid_request"),
    ({"patient_case": ["a"]}, "invalid_request"),
    ({"patient_case": "unexpected synthetic text"}, "unsupported_mock_case"),
    ({"patient_case": "bad\x00string"}, "invalid_case"),
    ({"sample_case_id": "case_404"}, "unknown_sample_case"),
    ({"sample_case_id": "case_001", "patient_case": "other"}, "invalid_case_selection"),
    ({**CASE, "case_id": "../unsafe"}, "invalid_request"),
    ({**CASE, "profile": "unknown"}, "invalid_request"),
    ({**CASE, "execution_mode": "disabled"}, "invalid_request"),
    ({**CASE, "retrieval": "dense"}, "invalid_request"),
    ({**CASE, "consensus": "single-pass"}, "invalid_request"),
    ({**CASE, "critic": "self-refine"}, "invalid_request"),
    ({**CASE, "critic": "refine"}, "critic_requires_consensus"),
    ({**CASE, "profile": "basic", "retrieval": "none"}, "conflicting_configuration"),
    ({**CASE, "provider_key": "fixture-sensitive-abc"}, "invalid_request"),
    ({**CASE, "provider_url": "https://fixture.invalid"}, "invalid_request"),
    ({**CASE, "planner_model": "invalid-model"}, "invalid_request"),
    ({**CASE, "graph_path": "/tmp/private-file"}, "invalid_request"),
    ({**CASE, "max_attempts": 100}, "invalid_request"),
    ({**CASE, "prompt": "fixture-sensitive-text"}, "invalid_request"),
])
def test_invalid_requests_are_sanitized(client, body, code):
    response = client.post(RUNS, json=body)
    _assert_error(response, 422, code)
    assert "fixture-sensitive" not in response.text and "private-file" not in response.text
    assert client.app.state.manager._records == {}


def test_body_case_and_content_type_limits():
    with _client(ApiSettings(max_case_chars=64, max_body_bytes=256)) as client:
        _assert_error(client.post(RUNS, json={"patient_case": "a" * 70}), 413, "case_too_large")
        _assert_error(client.post(RUNS, json={"patient_case": "a" * 300}), 413, "body_too_large")
        _assert_error(client.post(RUNS, content='{"ill-formed"'), 415, "unsupported_media_type")
        response = client.post(RUNS, content='{"ill-formed"', headers={"Content-Type": "application/json"})
        _assert_error(response, 422, "invalid_request")
        assert "ill-formed" not in response.text


def test_disabled_mode_and_server_attempt_budget():
    with _client(ApiSettings(max_model_attempts=20, allowed_retrieval=("none", "combined"))) as client:
        _assert_error(client.post(RUNS, json={**CASE, "execution_mode": "live"}), 403, "live_disabled")
        _assert_error(client.post(RUNS, json={**CASE, "retrieval": "text"}), 422, "configuration_not_allowed")
        _assert_error(client.post(RUNS, json={**CASE, "profile": "advanced-research"}), 422, "attempt_budget_exceeded")
        profiles = client.get("/api/v1/capabilities").json()["profiles"]
        assert {profile["profile"] for profile in profiles} == {"basic", "evidence-grounded"}


def test_live_misconfiguration_still_allows_explicit_mock(monkeypatch):
    def missing():
        raise ConfigurationError("Fake sensitive configuration context.")

    monkeypatch.setattr("app.api.workflow.load_settings", missing)
    with _client(ApiSettings(enable_live=True)) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["live"] == "misconfigured"
        assert client.get("/api/v1/capabilities").json()["execution_modes"] == ["mock"]
        response = client.post(RUNS, json={**CASE, "execution_mode": "live"})
        _assert_error(response, 503, "live_misconfigured")
        assert "Fake sensitive" not in response.text
        assert _complete(client, _submit(client, CASE))["execution_mode"] == "mock"


def test_provider_failure_remains_live_and_sanitized(monkeypatch, caplog):
    credential = "unit-placeholder-api-key-unique"
    secret = "sensitive-payload-marker-unique"
    observed = []
    caplog.set_level("INFO", logger="uvicorn.error.medagentx")

    class FailingTransport:
        def __init__(self, key):
            assert key.get_secret_value() == credential

        def __call__(self, request):
            observed.append(request.stage)
            raise ClientError(403, {"error": {"message": secret}})

        def close(self):
            pass

    monkeypatch.setattr("app.api.workflow.load_settings", lambda: Settings(planner_model="test-live", api_key=credential))
    monkeypatch.setattr("app.state.GeminiTransport", FailingTransport)
    with _client(ApiSettings(enable_live=True)) as client:
        assert client.get("/health/ready").json()["live"] == "configured"
        assert not observed
        loc = _submit(client, {**CASE, "execution_mode": "live"})
        status = _complete(client, loc)
        report = client.get(loc + "/report")
        assert status["state"] == "completed" and status["workflow"]["status"] == "failed"
        assert status["workflow"]["stages"]["planner"]["reason"] == "permission"
        assert status["report_status"] == "failed_upstream"
        assert report.json()["reproducibility"]["upstream_mode"] == "gemini"
        assert observed == ["planner"]
        for payload in (json.dumps(status), report.text, caplog.text):
            assert secret not in payload and credential not in payload


@pytest.mark.parametrize("case_id", list(SYNTHETIC_ROUTES))
def test_all_synthetic_cases_and_specialists(client, case_id):
    loc = _submit(client, {"sample_case_id": case_id, "profile": "basic", "case_id": f"test-{case_id}"})
    status = _complete(client, loc)
    assert status["workflow"]["status"] == "complete"
    report = ClinicalReport.model_validate_json(client.get(loc + "/report").content)
    assert report.case.case_id == f"test-{case_id}"
    assert report.reproducibility.upstream_mode == "mocked"
    assert set(report.planner.selected_specialists) == set(SYNTHETIC_ROUTES[case_id])


@pytest.mark.parametrize("retrieval,consensus,critic", [
    ("none", "disabled", "disabled"), ("text", "single", "cove"),
    ("graph", "deterministic", "deterministic"), ("combined", "adaptive", "refine"),
])
def test_retrieval_and_reasoning_enums(client, retrieval, consensus, critic):
    loc = _submit(client, {**CASE, "retrieval": retrieval, "consensus": consensus, "critic": critic})
    status = _complete(client, loc)
    assert status["state"] == "completed" and status["report_status"] != "validation_failed"
    assert status["configuration"] == {"profile": None, "retrieval": retrieval, "consensus": consensus, "critic": critic}
    report = ClinicalReport.model_validate_json(client.get(loc + "/report").content)
    enabled = {"combined": {"text", "graph"}, "none": set()}.get(retrieval, {retrieval})
    assert set(report.reproducibility.enabled_modalities) == enabled
    assert report.execution.consensus_mode == consensus and report.execution.critic_mode == critic
    assert report.clinical_review_required


def test_api_and_direct_workflow_report_match_without_extra_invocations(caplog):
    calls = []
    caplog.set_level("INFO", logger="uvicorn.error.medagentx")

    def observe(case, **options):
        calls.append(options["execution_id"])
        return run_planner(case, **options)

    with _client(ApiSettings(), runner=observe) as client:
        loc = _submit(client, {**CASE, "profile": "advanced-research", "execution_mode": "mock"})
        status = _complete(client, loc)
        response = client.get(loc + "/report")
        report = ClinicalReport.model_validate_json(response.content)
        markdown = client.get(loc + "/report/markdown")
        assert markdown.headers["content-type"].startswith("text/markdown")
        assert markdown.text == render_markdown(report)
        assert report.safety.high_risk_concerns.keys() == {"Cardiology"}
        assert report.evidence and report.critic.coverage.unchecked
        assert report.reproducibility.fingerprints["planner"]["schema_sha256"]
        service = client.app.state.workflow
        case = service.samples["case_002"].patient_case
        assert case not in json.dumps(status) and case not in caplog.text
        assert "run_finished" in caplog.text
        assert response.headers["cache-control"] == markdown.headers["cache-control"] == "no-store"
        direct = run_planner(case, case_id="case_002", report=True, invoker=synthetic_invoker("case_002"),
                             settings=service.mock_settings, retrieval=RetrievalConfig(corpus_path=service.text_path),
                             knowledge_graph=service.graph_config, consensus=ConsensusConfig(mode="adaptive"),
                             critic=CriticConfig(mode="refine"))
        assert report.content_sha256 == direct["report"].content_sha256
        assert report.reproducibility.upstream_run_id == status["workflow"]["upstream_run_id"]
        assert status["estimated_max_model_attempts"] == 25
        assert 0 < status["workflow"]["model_attempt_count"] <= status["estimated_max_model_attempts"]
        assert calls == [UUID(status["run_id"])]
        assert client.delete(loc).status_code == 204
        _assert_error(client.get(loc + "/report"), 404, "unknown_run")


@pytest.mark.parametrize("kind,profile,expected", [
    ("Neurology", "basic", "partial"),
    ("critic_answer", "advanced-research", "degraded"),
    ("planner", "basic", "failed_upstream"),
])
def test_workflow_failures_return_valid_reports(kind, profile, expected):
    def incomplete(case, **options):
        respond = options["invoker"]
        options["invoker"] = lambda request: ModelResponse({}) if request.stage == kind else respond(request)
        return run_planner(case, **options)

    with _client(ApiSettings(), runner=incomplete) as client:
        loc = _submit(client, {**CASE, "profile": profile})
        status = _complete(client, loc)
        assert status["state"] == "completed" and status["report_status"] == expected
        assert status["report_available"]
        report = ClinicalReport.model_validate_json(client.get(loc + "/report").content)
        assert report.status == expected and report.clinical_review_required


def test_validation_failed_report_keeps_execution_and_withholds_sections(monkeypatch):
    def tamper(state, run, status):
        suspect = state.copy()
        suspect["consensus_output"] = state["consensus_output"].model_copy(deep=True)
        suspect["consensus_output"].safety_concerns.clear()
        return assemble_report(suspect, run, status)

    monkeypatch.setattr("app.report.workflow.assemble_report", tamper)
    with _client(ApiSettings()) as client:
        loc = _submit(client, {**CASE, "profile": "evidence-grounded"})
        status = _complete(client, loc)
        assert status["state"] == "completed" and status["error_code"] == "report_validation_failed"
        report = ClinicalReport.model_validate_json(client.get(loc + "/report").content)
        assert report.status == "validation_failed" and report.source == "execution_only"
        assert not report.evidence and not report.hypothesis_ids


def test_failed_job_and_unknown_runs_remain_distinct(caplog):
    marker = "private exception marker"
    caplog.set_level("INFO", logger="uvicorn.error.medagentx")

    def unexpected(*args, **kwargs):
        raise RuntimeError(marker)

    with _client(ApiSettings(), runner=unexpected) as client:
        loc = _submit(client, CASE)
        failed = _complete(client, loc)
        assert failed["state"] == "failed" and failed["error_code"] == "workflow_execution_error"
        assert failed["workflow"] is None and not failed["report_available"]
        _assert_error(client.get(loc + "/report"), 409, "run_failed")
        _assert_error(client.get(f"{RUNS}/{uuid4()}"), 404, "unknown_run")
        _assert_error(client.get(f"{RUNS}/not-a-run-id"), 422, "invalid_request")
        assert marker not in caplog.text and marker not in json.dumps(failed)


def test_queue_saturation_cancellation_and_isolation():
    began, release = Event(), Event()
    handled = []

    def slow(case, **options):
        handled.append(options["case_id"])
        if options["case_id"] == "case_001":
            began.set()
            assert release.wait(8)
        return run_planner(case, **options)

    with _client(ApiSettings(max_concurrent_runs=1, max_queued_runs=1), runner=slow) as client:
        try:
            first = _submit(client, {"sample_case_id": "case_001"})
            assert began.wait(5)
            assert client.get(first).json()["state"] == "running"
            _assert_error(client.get(first + "/report"), 409, "report_pending")
            _assert_error(client.delete(first), 409, "run_active")
            queued = _submit(client, CASE)
            assert client.get(queued).json()["state"] == "queued"
            _assert_error(client.get(queued + "/report/markdown"), 409, "report_pending")
            saturated = client.post(RUNS, json={"sample_case_id": "case_003"})
            _assert_error(saturated, 429, "queue_full")
            assert saturated.headers["retry-after"] == "1"
            assert client.delete(queued).status_code == 204
            _assert_error(client.get(queued), 404, "unknown_run")
            third = _submit(client, {"sample_case_id": "case_003"})
        finally:
            release.set()
        assert _complete(client, first)["report_status"] == "complete"
        assert _complete(client, third)["report_status"] == "complete"
        assert [client.get(location + "/report").json()["case"]["case_id"] for location in (first, third)] == [
            "case_001", "case_003"
        ]
        assert handled == ["case_001", "case_003"]


def test_local_cors_and_no_sensitive_echo(client):
    allowed = "http://localhost:5173"
    headers = {"Origin": allowed, "Access-Control-Request-Method": "POST",
               "Access-Control-Request-Headers": "Content-Type"}
    preflight = client.options(RUNS, headers=headers)
    assert preflight.status_code == 200 and preflight.headers["access-control-allow-origin"] == allowed
    assert preflight.headers["cache-control"] == "no-store"
    assert "access-control-allow-credentials" not in preflight.headers
    invalid = client.options(RUNS, headers={**headers, "Access-Control-Request-Headers": "Authorization"})
    _assert_error(invalid, 400, "invalid_preflight")
    rejected = client.post(RUNS, json=CASE, headers={"Origin": "https://fixture.invalid"})
    _assert_error(rejected, 403, "origin_not_allowed")
    assert "access-control-allow-origin" not in rejected.headers
    _assert_error(client.get("/health/live", headers={"Host": "fixture.invalid"}), 400, "invalid_host")
    valid_error = client.post(RUNS, json={}, headers={"Origin": allowed})
    assert valid_error.headers["access-control-allow-origin"] == allowed
    large = client.post(RUNS, json={"patient_case": "x" * 40_000}, headers={"Origin": allowed})
    _assert_error(large, 413, "body_too_large")
    assert large.headers["access-control-allow-origin"] == allowed


def test_missing_text_dependency_is_distinct_from_artifact_availability(monkeypatch):
    def missing(name):
        assert name == "numpy"
        raise ImportError("Fixture dependency unavailable.")

    monkeypatch.setattr("app.api.workflow.import_module", missing)
    with _client(ApiSettings()) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["text_dependency"] == "unavailable"
        assert ready.json()["artifacts"]["text"] == "available"
        modes = client.get("/api/v1/capabilities").json()["retrieval_modes"]
        assert modes == ["none", "text", "graph"]
        loc = _submit(client, {**CASE, "retrieval": "text"})
        assert _complete(client, loc)["report_status"] == "complete"
        _assert_error(client.post(RUNS, json={**CASE, "retrieval": "combined"}), 503, "text_dependency_unavailable")


def test_both_workers_can_run_and_the_other_job_survives_failure():
    started = {case_id: Event() for case_id in SYNTHETIC_ROUTES}
    release = Event()

    def concurrent(case, **options):
        case_id = options["case_id"]
        started[case_id].set()
        assert release.wait(5)
        if case_id == "case_001":
            raise RuntimeError("Controlled failure.")
        return run_planner(case, **options)

    with _client(ApiSettings(max_concurrent_runs=2, max_queued_runs=0), runner=concurrent) as client:
        try:
            first = _submit(client, {"sample_case_id": "case_001"})
            second = _submit(client, CASE)
            assert started["case_001"].wait(5) and started["case_002"].wait(5)
            assert client.get(first).json()["state"] == client.get(second).json()["state"] == "running"
            _assert_error(client.post(RUNS, json={"sample_case_id": "case_003"}), 429, "queue_full")
        finally:
            release.set()
        assert _complete(client, first)["state"] == "failed"
        assert _complete(client, second)["state"] == "completed"
        assert client.get(second + "/report").json()["case"]["case_id"] == "case_002"


def test_archive_persists_bundled_mock_independent_of_run_receipt(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDAGENTX_ARCHIVE_PATH", str(tmp_path / "archive.sqlite3"))
    with _client(ApiSettings()) as client:
        location = _submit(client, CASE)
        status = _complete(client, location)
        history = f"/api/v1/history/{status['run_id']}"
        report = client.get(location + "/report").json()
        assert client.post(history, json={}).json()["report"]["content_sha256"] == report["content_sha256"]
        assert client.delete(location).status_code == 204
    with _client(ApiSettings()) as client:
        assert len(client.get("/api/v1/history").json()) == 1
        assert client.get(history + "/markdown").status_code == 200
        assert client.delete(history).status_code == 204
        assert client.get("/api/v1/history").json() == []


def test_archive_rejects_custom_case_identifier(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDAGENTX_ARCHIVE_PATH", str(tmp_path / "archive.sqlite3"))
    with _client(ApiSettings()) as client:
        status = _complete(client, _submit(client, {**CASE, "case_id": "custom-case"}))
        _assert_error(client.post(f"/api/v1/history/{status['run_id']}", json={}), 422, "archive_ineligible")
