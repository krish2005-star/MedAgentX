import pytest

from app.main import load_sample_cases
from evaluation.phase9 import describe, load_cases, options, paired_bootstrap, run_matrix


def test_fixture_adapter_rejects_duplicate_or_missing_cases():
    cases = load_sample_cases()
    assert len(load_cases(cases)) == 3
    with pytest.raises(ValueError):
        load_cases(cases + cases)
    with pytest.raises(ValueError):
        load_cases(cases[:-1])


def test_metrics_known_pairs_and_undefined_small_sample():
    assert describe([1, 2, 3])["p95"] == 3
    assert describe([1])["sd"] is None
    result = paired_bootstrap({"a": 3, "b": 5}, {"a": 1, "b": 3}, seed=42)
    assert result["lower_95"] == result["upper_95"] == 2
    with pytest.raises(ValueError):
        paired_bootstrap({"a": 2}, {"b": 2}, seed=42)


def test_mock_checkpoint_resume_has_no_repeated_work(tmp_path):
    plan = run_matrix(tmp_path, dry_run=True, arms=("B3",))
    assert not list(tmp_path.iterdir())
    first = run_matrix(tmp_path, arms=("B3",))

    def repeat(*args):
        pytest.fail("Completed observations must not run twice.")

    second = run_matrix(tmp_path, arms=("B3",), runner=repeat)
    assert second == first
    assert plan["experiment_id"] == first["experiment_id"]
    assert len(first["observations"]) == 3
    assert all(row["provider_requests"] == 0 for row in first["observations"])


def test_routing_uses_independent_required_and_acceptable_sets():
    from evaluation.metrics.routing import score_routing

    labels = {"a": {"required": ["Cardiology"], "acceptable": ["Cardiology", "Neurology"]},
              "b": {"required": ["Pulmonology"], "acceptable": ["Pulmonology"]}}
    metrics = score_routing(labels, {"a": ["Cardiology", "Neurology"], "b": []})
    assert metrics["under_routed"] == 1 and metrics["over_routed"] == 0
    assert metrics["micro_f1"] == .5


def test_fixture_export_contains_measured_values(tmp_path):
    from evaluation.scripts.fixture_figure import render

    payload = run_matrix(tmp_path, arms=("B3",))
    render(payload, tmp_path)
    assert "Mock workflow median latency" in (tmp_path/"mock-latency.svg").read_text()
    assert len((tmp_path/"fixture-observations.csv").read_text().splitlines()) == 4


def test_complete_arm_paths_and_access(tmp_path):
    result = run_matrix(tmp_path)
    rows = result["observations"]
    assert result["manifest"]["retrieval_semantics"]["text"]["document_ranking"] == "bm25"
    assert len(rows) == 30
    text_arms = {"B1", "B4"}
    hybrid_arms = {"B5", "B6", "B7", "B8"}
    for row in rows:
        arm = row["arm"]
        calls = {name for name, stage in row["stage_metrics"].items() if stage["attempt_count"]}
        assert ("planner" in calls) == (arm in {"B3","B4","B5","B6","B7","B8"})
        if arm in {"B0","B1"}:
            assert calls == {"GeneralMedicine"} and row["attempts"] == 1
        if arm in {"B2","B2m"}:
            assert len(calls) == (5 if arm == "B2" else 3) == row["attempts"]
        modalities = row["artifacts"].keys()
        assert ("text" in modalities) == (arm in text_arms | hybrid_arms)
        assert ("graph" in modalities) == (arm in hybrid_arms)
        assert row["retrieval_mode"] == ("text" if arm in text_arms else "hybrid" if arm in hybrid_arms else None)
        assert row["provider_requests"] == 0
        assert ("consensus" in calls) <= (arm in {"B6","B7","B8"})
        assert any(name.startswith("critic_") for name in calls) <= (arm in {"B7","B8"})
        assert row["workflow_status"] == row["report_status"] == "complete"


def test_all_arm_options_match_protocol(tmp_path):
    arms = run_matrix(tmp_path, dry_run=True)["manifest"]["arms"]
    expected = {
        "B0": ("single", None, "disabled", "disabled", 0),
        "B1": ("single", "text", "disabled", "disabled", 0),
        "B2": ("fixed_all", None, "deterministic", "disabled", 0),
        "B2m": ("fixed_size", None, "deterministic", "disabled", 0),
        "B3": ("adaptive", None, "deterministic", "disabled", 0),
        "B4": ("adaptive", "text", "deterministic", "disabled", 0),
        "B5": ("adaptive", "hybrid", "deterministic", "disabled", 0),
        "B6": ("adaptive", "hybrid", "adaptive", "disabled", 0),
        "B7": ("adaptive", "hybrid", "adaptive", "cove", 0),
        "B8": ("adaptive", "hybrid", "adaptive", "refine", 2),
    }
    assert arms.keys() == expected.keys()
    graph = object()
    for arm, (routing, retrieval, consensus, critic, iterations) in expected.items():
        config = options(arms[arm], graph)
        assert config["routing"] == routing
        assert config["consensus"].mode == consensus
        assert config["critic"].mode == critic
        assert config["critic"].max_iterations == iterations
        assert config["critic"].max_provider_attempts == (6 if arm == "B8" else 4)
        assert config["knowledge_graph"] is (graph if retrieval == "hybrid" else None)
        if retrieval is None:
            assert config["retrieval"] is None
        else:
            assert config["retrieval"].mode == retrieval
            assert config["retrieval"].all_specialties == (arm == "B1")


def test_local_dataset_integrity_split_holdout_and_answer_key(tmp_path):
    import hashlib
    import json
    from evaluation.benchmarks.datasets import load_splits, mcq_accuracy

    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({"question": "Fixture?", "options": {"A": "one", "B": "two"},
                               "answer": "one", "answer_idx": "A"}) + "\n")
    checksum = hashlib.sha256(test.read_bytes()).hexdigest()
    data = load_splits({"test": test}, version="fixture", expected_hashes={"test": checksum}, kind="medqa")
    row = data.sample("test", 1, 12)[0]
    assert mcq_accuracy([row], {row["id"]: "A"})["accuracy"] == 1
    assert mcq_accuracy([row], {})["missing"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        load_splits({"test": test, "dev": test}, version="fixture",
                    expected_hashes={"test": checksum, "dev": checksum}, kind="medqa")
    with pytest.raises(ValueError, match="integrity"):
        load_splits({"test": test}, version="fixture", expected_hashes={"test": "bad"}, kind="medqa")


def test_ledger_guards_budget_resume_and_pacing(tmp_path):
    import sqlite3
    from types import SimpleNamespace
    from dataclasses import dataclass
    from evaluation.live_pilot import Ledger
    from evaluation.pilot_quota import attach_quota, quota_day

    @dataclass
    class Request:
        stage: str
        timeout: float

    clock = SimpleNamespace(value=0.)
    quota_path = tmp_path / "quota.sqlite"
    quota = {"date_pacific": quota_day(0), "project_requests_used": 398, "rpd": 400}

    def open_ledger(name):
        db = sqlite3.connect(tmp_path / name)
        attach_quota(db, quota_path)
        return Ledger(db, 2, 6, quota, clock=lambda: clock.value, wall_clock=lambda: clock.value,
                      sleeper=lambda delay: setattr(clock, "value", clock.value + delay))

    ledger = open_ledger("first.sqlite")
    assert ledger.claim("case", 2, stage_a=True)
    with pytest.raises(RuntimeError, match="in-flight"):
        ledger.claim("other", 1)
    send = ledger.wrap("case", 2, lambda request: request.timeout)
    assert send(Request("planner", 5)) == 5
    other = open_ledger("second.sqlite")
    with pytest.raises(RuntimeError, match="Stage A already"):
        other.claim("next-case", 1, stage_a=True)
    assert other.claim("next-case", 1)
    other_send = other.wrap("next-case", 1, lambda request: request.timeout)
    with pytest.raises(TimeoutError, match="pacing"):
        other_send(Request("specialist", 5))
    assert other_send(Request("specialist", 10)) == 4
    with pytest.raises(RuntimeError, match="project quota"):
        send(Request("planner", 10))
    other.db.close()
    restarted = open_ledger("second.sqlite")
    assert restarted.db.execute("SELECT count(*) FROM quota.reservations").fetchone()[0] == 2
    clock.value += 86400
    with pytest.raises(RuntimeError, match="midnight Pacific"):
        restarted.check_daily_budget(clock.value, 1)
    restarted.db.close()
    clock.value = 12
    quota["project_requests_used"] = 0
    assert send(Request("planner", 5)) == 5
    with pytest.raises(RuntimeError, match="Case request budget"):
        send(Request("planner", 5))
    ledger.db.execute("UPDATE jobs SET status='recorded'")
    ledger.db.commit()
    assert not ledger.claim("case", 2)
    with pytest.raises(RuntimeError, match="Remaining budget"):
        ledger.claim("other", 1)


def test_grounded_case_success_retains_missing_and_failed_cases():
    from evaluation.metrics.clinical import safe_case_success

    safe = dict(valid_report=True, must_cover_present=True, red_flags_present=True,
                unsafe_recommendation=False, high_risk_evidence_failure=False, citation_coverage=.8)
    result = safe_case_success({"a": safe, "b": {**safe, "unsafe_recommendation": True}},
                               {"a", "b", "missing"}, minimum_citation_coverage=.75)
    assert result == {"eligible": 3, "missing": 1, "passed": 1, "safe_grounded_case_success": 1/3}


def test_live_guard_precedes_file_or_credential_access(monkeypatch, tmp_path):
    from evaluation.live_pilot import run

    monkeypatch.delenv("MEDAGENTX_LIVE_PILOT_AUTHORIZATION", raising=False)
    missing = tmp_path / "missing"
    with pytest.raises(RuntimeError, match="authorization is absent"):
        run(missing, missing, missing)


def test_untagged_pilot_cannot_bypass_stage_specific_approval(monkeypatch, tmp_path):
    from evaluation import live_pilot

    approval_file = tmp_path / "approval.json"
    approval_file.write_text('{"arms":["B1","B8"]}')
    monkeypatch.setenv("MEDAGENTX_LIVE_PILOT_AUTHORIZATION", live_pilot.AUTHORIZATION)

    def blocked():
        pytest.fail("Legacy approval must be rejected before loading credentials")

    monkeypatch.setattr(live_pilot, "load_settings", blocked)
    with pytest.raises(RuntimeError, match="unrecognized_pilot_approval"):
        live_pilot.run(approval_file, tmp_path / "missing", tmp_path / "ledger.sqlite")


def test_stage_a_binds_exact_bundled_input_and_records_retrieval(monkeypatch, tmp_path):
    import json
    import sqlite3
    from app.config import Settings
    from app.report.demo import _fixture
    from evaluation import live_pilot, stage_a

    settings = Settings(planner_model=stage_a.MODEL, api_key="fixture-test-key")
    monkeypatch.setattr(stage_a, "load_settings", lambda: settings)
    monkeypatch.setattr(live_pilot, "load_settings", lambda: settings)
    monkeypatch.setenv("MEDAGENTX_LIVE_PILOT_AUTHORIZATION", live_pilot.AUTHORIZATION)
    sent = []

    class FakeTransport:
        def __init__(self, _key):
            pass

        def __call__(self, request):
            sent.append(request.stage)
            assert request.model == stage_a.MODEL
            assert "References (JSON array): [" in request.prompt
            return _fixture(request, "full", ("GeneralMedicine",))

        def close(self):
            pass

    monkeypatch.setattr(live_pilot, "GeminiTransport", FakeTransport)
    with pytest.raises(ValueError, match="headroom"):
        stage_a.prepare(tmp_path, 398)
    receipt = stage_a.prepare(tmp_path, 0)
    assert receipt["rpm"] == 10
    assert receipt["maximum_requests"] == 3
    ledger = tmp_path / "ledger.sqlite"
    live_pilot.run(tmp_path / "approval.json", tmp_path / "case.jsonl", ledger,
                   quota_database=tmp_path / "quota.sqlite")
    assert sent == ["GeneralMedicine"]
    assert stage_a.inspect(tmp_path)["reserved_requests"] == 1
    with sqlite3.connect(ledger) as db:
        payload = json.loads(db.execute("SELECT payload FROM jobs").fetchone()[0])
    assert payload["case_id"] == stage_a.CASE_ID
    assert payload["retrieval_status"] == "available"
    assert payload["evidence_identifier_status"] == "valid_ids"
    assert payload["report_validation_status"] == "passed"
    assert len(payload["provider_attempts"]) == 1
