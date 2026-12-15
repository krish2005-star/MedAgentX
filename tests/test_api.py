import asyncio
from threading import Event, Thread
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.api.config import ApiSettings, load_api_settings
from app.api.errors import ApiProblem
from app.api.execution import ExecutionManager
from app.api.middleware import HttpBoundary
from app.api.schemas import WorkflowOptions
from app.api.workflow import Submission, WorkflowResult, maximum_attempts
from app.config import Settings
from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.report.demo import run_demo


def test_api_environment_limits_and_origins(monkeypatch):
    monkeypatch.setenv("MEDAGENTX_API_MAX_CONCURRENT_RUNS", "3")
    monkeypatch.setenv("MEDAGENTX_API_ALLOWED_RETRIEVAL", "none,text, text")
    monkeypatch.setenv("MEDAGENTX_API_CORS_ORIGINS", "http://localhost:5173, http://127.0.0.1:5173")
    config = load_api_settings()
    assert config.max_concurrent_runs == 3
    assert config.allowed_retrieval == ("none", "text")
    assert config.limits().max_model_attempts == 32
    assert not config.enable_live
    assert config.cors_origins == ("http://localhost:5173", "http://127.0.0.1:5173")


@pytest.mark.parametrize("options", [
    {"cors_origins": ("*",)}, {"cors_origins": ("http://nonlocal.invalid:5173",)},
    {"cors_origins": ("http://localhost:5173/anything",)}, {"max_queued_runs": -1},
    {"max_case_chars": 100_000}, {"allowed_critic": ()}, {"retention_seconds": 0},
])
def test_server_policy_rejects_invalid_settings(options):
    with pytest.raises(ValidationError):
        ApiSettings(**options)


@pytest.mark.parametrize("consensus,critic,extra", [
    ("disabled", "disabled", 0), ("deterministic", "deterministic", 0), ("single", "disabled", 1),
    ("adaptive", "cove", 7), ("adaptive", "refine", 7),
])
def test_maximum_attempts_includes_existing_stage_limits(consensus, critic, extra):
    slots = maximum_attempts(Settings(planner_model="gemini-fixture", max_attempts=2),
                            ConsensusConfig(mode=consensus), CriticConfig(mode=critic))
    assert slots == 12 + extra


def _submission(label="fixture"):
    return Submission("mock", WorkflowOptions(), 18, label, case_id="case_002", mock_case_id="case_002")


@pytest.fixture(scope="module")
def workflow_result():
    from app.api.schemas import WorkflowSummary

    result = run_demo("critic-disabled")
    report, metadata = result["report"], result["metadata"]
    return WorkflowResult(report, WorkflowSummary(
        upstream_run_id=metadata["run_id"], status=metadata["status"], model_attempt_count=metadata["attempt_count"],
        retry_count=metadata["retry_count"], usage=metadata["usage"], usage_coverage=metadata["usage_coverage"],
        latency_seconds=metadata["latency_seconds"], report_latency_seconds=report.reproducibility.report_latency_seconds,
        stages={},
    ))


def _wait_state(manager, run_id, state):
    with manager._condition:
        assert manager._condition.wait_for(lambda: manager.status(run_id).state == state, timeout=5)


def test_retention_expiration_and_capacity_eviction(workflow_result):
    time = [0.]
    manager = ExecutionManager(ApiSettings(max_retained_runs=1, retention_seconds=20).limits(),
                               lambda _id, _job: workflow_result, clock=lambda: time[0])
    try:
        first = manager.submit(_submission(), uuid4())
        _wait_state(manager, first.run_id, "completed")
        second = manager.submit(_submission(), uuid4())
        _wait_state(manager, second.run_id, "completed")
        with pytest.raises(ApiProblem, match="unknown_run"):
            manager.status(first.run_id)
        assert manager.report(second.run_id) == workflow_result.report
        time[0] = 20
        with pytest.raises(ApiProblem, match="unknown_run"):
            manager.report(second.run_id)
    finally:
        manager.close()
    assert all(not thread.is_alive() for thread in manager._workers)


def test_shutdown_discards_queued_jobs_and_waits_for_running_work(workflow_result):
    began, release, closed = Event(), Event(), Event()
    calls = []

    def execute(_id, job):
        calls.append(job.patient_case)
        began.set()
        assert release.wait(5)
        return workflow_result

    manager = ExecutionManager(ApiSettings(max_concurrent_runs=1, max_queued_runs=1).limits(), execute)
    thread = Thread(target=lambda: (manager.close(), closed.set()))
    try:
        active = manager.submit(_submission("active"), uuid4())
        assert began.wait(5)
        queued = manager.submit(_submission("queued"), uuid4())
        assert manager.status(active.run_id).state == "running"
        thread.start()
        with manager._condition:
            assert manager._condition.wait_for(lambda: not manager.accepting, timeout=5)
        assert not closed.is_set()
        with pytest.raises(ApiProblem, match="execution_unavailable"):
            manager.submit(_submission("excess"), uuid4())
        with pytest.raises(ApiProblem, match="unknown_run"):
            manager.status(queued.run_id)
    finally:
        release.set()
        if thread.ident is None:
            manager.close()
        else:
            thread.join(5)
    assert closed.is_set() and calls == ["active"]
    assert all(not thread.is_alive() for thread in manager._workers)


def test_http_body_read_timeout_and_stream_limit():
    boundary = HttpBoundary(None, settings=ApiSettings(body_timeout_seconds=0.01, max_body_bytes=256))

    async def no_chunk():
        await asyncio.Event().wait()

    async def test():
        with pytest.raises(ApiProblem, match="request_timeout") as error:
            await boundary._read_body(no_chunk)
        assert error.value.status == 408
        parts = iter((
            {"type": "http.request", "body": b"a" * 200, "more_body": True},
            {"type": "http.request", "body": b"b" * 57, "more_body": False},
        ))

        async def receive():
            return next(parts)

        with pytest.raises(ApiProblem, match="body_too_large") as error:
            await boundary._read_body(receive)
        assert error.value.status == 413

    asyncio.run(test())
