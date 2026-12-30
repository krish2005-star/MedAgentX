from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app import local_llm, local_patient
from app.api.config import ApiSettings
from app.api.main import create_app
from app.config import Settings
from app.gemini import LocalModelError, ModelCalls, ModelResponse
from app.main import run_planner
from app.report.demo import _fixture
from app.report.patient import PatientIntake
from app.schemas import RoutedPlannerOutput

CASES = {"L1": "stage-1.json", "L2": "stage-2.json", "L3": "local-unseen-v1.json"}
DATA = Path(__file__).resolve().parents[1] / "data/phase13a"


def intake_for(stage):
    return PatientIntake.model_validate_json((DATA / CASES[stage]).read_bytes())


class ControlledLocal:
    def __init__(self, roles, *, unsupported_citation=False):
        self.roles = roles
        self.unsupported_citation = unsupported_citation
        self.stages = []
        self.evidence = {}
        self.stopped = False

    def __call__(self, request):
        self.stages.append(request.stage)
        if request.stage in self.roles:
            labels = ("References (JSON array): ", "Graph relationships (JSON array): ")
            self.evidence[request.stage] = tuple(
                json.loads(request.prompt.partition(label)[2].splitlines()[0]) for label in labels
            )
        result = _fixture(request, "full", self.roles)
        if self.unsupported_citation and request.stage == self.roles[-1]:
            payload = dict(result.payload)
            payload["evidence_supported_findings"] = [
                {"statement": "A controlled out-of-scope reference", "evidence_ids": ["ev-" + "0" * 24]}
            ]
            result = ModelResponse(payload)
        return replace(result, revision=local_llm.MODEL_REVISION,
                       usage={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}, finish_reason="STOP")

    def provenance(self):
        return {"model_sha256": local_llm.MODEL_SHA, "mode": "controlled_test", "dispatches": len(self.stages)}

    def cancel(self):
        self.stopped = True


@pytest.fixture
def evidence():
    retrieval, graph = local_patient.evidence_config()
    try:
        local_patient.evidence_fingerprints(retrieval, graph)
    except FileNotFoundError:
        pytest.skip("Optional pinned text, BGE and graph artifacts are unavailable.")
    return retrieval, graph


@pytest.mark.parametrize(("stage", "roles"), [
    ("L1", ("Pulmonology",)),
    ("L2", ("Cardiology", "Neurology")),
    ("L3", ("Gastroenterology", "GeneralMedicine")),
])
def test_controlled_local_workflow(evidence, stage, roles):
    retrieval, graph = evidence
    worker = ControlledLocal(roles)
    result = run_planner(
        intake_for(stage).case_text(), invoker=worker, local_provider=True,
        settings=Settings(planner_model=local_llm.MODEL, max_attempts=1),
        retrieval=retrieval, knowledge_graph=graph,
        consensus=local_patient.ConsensusConfig(mode="adaptive"),
        critic=local_patient.CriticConfig(mode="refine"), report=True,
    )
    report, meta = result["report"], result["metadata"]
    assert meta["mode"] == report.reproducibility.upstream_mode == "local"
    assert meta["retry_count"] == 0 and meta["attempt_count"] <= 13
    assert meta["retrieval"]["mode"] == "bge_hybrid"
    assert meta["retrieval"]["specialists"][roles[0]]["status"] == "available"
    assert meta["knowledge_graph"]["provenance"]["dataset"]["name"].startswith("PrimeKG")
    assert set(worker.evidence) == set(roles)
    assert all(text for text, _ in worker.evidence.values())
    if stage == "L1":
        assert worker.evidence["Pulmonology"][1]
    assert report.validation_status == "passed"
    assert {"planner", "critic_answer", "critic_compare", "critic_refine_1", "critic_recheck_1"} <= set(worker.stages)
    if len(roles) > 1:
        assert "consensus" in worker.stages
    if stage == "L2":
        assert sum(stage.startswith("debate_") for stage in worker.stages) == 2


def test_out_of_scope_citation_preserves_other_assessment(evidence):
    retrieval, graph = evidence
    worker = ControlledLocal(("Cardiology", "Neurology"), unsupported_citation=True)
    result = run_planner(intake_for("L2").case_text(), invoker=worker, local_provider=True,
                         settings=Settings(planner_model=local_llm.MODEL), retrieval=retrieval,
                         knowledge_graph=graph, report=True)
    assert set(result["specialist_outputs"]) == {"Cardiology"}
    assert result["metadata"]["status"] == "partial"
    assert result["metadata"]["stages"]["Neurology"]["reason"] == "validation"
    assert result["metadata"]["retry_count"] == 0


@pytest.mark.parametrize("change", [
    {"complexity": "UNKNOWN"}, {"selected_specialists": ["FakeSpecialist"]}, {"case_summary": None},
])
def test_local_retains_planner_validation(change):
    roles = ("Pulmonology",)
    def invalid(request):
        return ModelResponse({**_fixture(request, "full", roles).payload, **change})
    calls = ModelCalls(Settings(planner_model=local_llm.MODEL, max_attempts=3), invalid, monotonic()+60, local=True)
    assert calls.invoke("planner", "toy", "toy", RoutedPlannerOutput) == (None, "validation")
    assert calls.stages["planner"]["attempt_count"] == 1


@pytest.mark.parametrize(("payload", "stop", "produced", "expected"), [
    ('{"label":"safe"}', "eos", 4, "valid"), ('{"label":"x","label":"y"}', "eos", 6, "invalid"),
    ("{", "eos", 1, "invalid"), ("", "eos", 0, "invalid"), ("{", "limit", 4, "invalid"),
    ('{"label":"safe"}', "eos", 9, "local_integrity"), ("<think>private</think>", "eos", 4, "invalid"),
])
def test_runtime_validates_output_and_accounting(monkeypatch, payload, stop, produced, expected):
    from pydantic import BaseModel

    class Toy(BaseModel):
        label: str

    worker = local_llm.LocalRuntime()
    monkeypatch.setattr(worker, "_deadline", lambda _: nullcontext(monotonic()+60))
    monkeypatch.setattr(worker, "_tokens", lambda *_: ([1, 2], "toy"))
    monkeypatch.setattr(worker, "_completion", lambda *_: (payload, {
        "stop_type": stop, "tokens_evaluated": 2, "tokens_predicted": produced, "truncated": False,
    }, None))
    if expected == "local_integrity":
        with pytest.raises(LocalModelError, match=expected):
            worker.generate("toy", Toy, 8, 1)
    else:
        response = worker.generate("toy", Toy, 8, 1)
        assert response.invalid is (expected == "invalid")
        if response.invalid:
            assert response.payload is None


def test_context_and_aggregate_guards_precede_generation(monkeypatch):
    worker = local_llm.LocalRuntime(local_llm.LocalLimits(context=512, request_input=16,
                                                         request_output=8, workflow_output=8))
    monkeypatch.setattr(worker, "_deadline", lambda _: nullcontext(monotonic()+60))
    monkeypatch.setattr(worker, "_tokens", lambda *_: ([1] * 17, "toy"))
    with pytest.raises(LocalModelError, match="local_context"):
        worker.generate("toy", None, 8, 1)
    assert worker.dispatched == 0
    monkeypatch.setattr(worker, "_tokens", lambda *_: ([1] * 16, "toy"))
    worker.output_reserved = 8
    with pytest.raises(LocalModelError, match="local_budget"):
        worker.generate("toy", None, 8, 1)
    assert worker.dispatched == 0


def test_memory_rejection_releases_worker_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(local_llm, "verify_install", lambda _: (None, None))
    monkeypatch.setattr(local_llm, "_available_kib", lambda: 10)
    for _ in range(2):
        with pytest.raises(LocalModelError, match="local_memory"):
            with local_llm.LocalRuntime(root=tmp_path):
                pytest.fail("The model started below its memory reservation.")


def test_one_worker_lock_and_cancelled_invocation(monkeypatch, tmp_path):
    monkeypatch.setattr(local_llm, "verify_install", lambda _: (None, None))
    monkeypatch.setattr(local_llm, "_available_kib", lambda: 9 * 1024 * 1024)
    monkeypatch.setattr(local_llm.LocalRuntime, "_start", lambda *_: None)
    with local_llm.LocalRuntime(root=tmp_path) as worker:
        with pytest.raises(LocalModelError, match="local_busy"):
            with local_llm.LocalRuntime(root=tmp_path):
                pytest.fail("A second runtime acquired the model lock.")
        worker.cancel()
        with pytest.raises(LocalModelError, match="local_cancelled"):
            worker.generate("toy", None, 8, 1)
    with local_llm.LocalRuntime(root=tmp_path):
        pass


def _approval(tmp_path, intake, *, status="authorized"):
    data = local_patient.proposal("L2", intake)
    data.update(status=status, private_local_evidence_approved=True,
                expires_at=(datetime.now(timezone.utc)+timedelta(minutes=10)).isoformat())
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(data))
    path.chmod(0o600)
    return path, sha256(path.read_bytes()).hexdigest()


def test_admin_local_approval_and_patient_api(monkeypatch, tmp_path, evidence):
    monkeypatch.setattr(local_patient, "INSTALL", tmp_path)
    intake = intake_for("L2")
    worker = ControlledLocal(("Cardiology", "Neurology"))
    path, digest = _approval(tmp_path, intake)
    pilot = local_patient.LocalPatientPilot(path, digest, runtime_factory=lambda _: nullcontext(worker))
    with TestClient(create_app(ApiSettings(max_concurrent_runs=1, max_queued_runs=0), local_patient=pilot), base_url="http://127.0.0.1") as client:
        base = "/api/v1/patient-assessments/local"
        assert client.get("/api/v1/capabilities").json()["local_patient_available"]
        changed = intake.model_copy(update={"warning_signs": True})
        assert client.post(base, json=changed.model_dump()).status_code == 403
        accepted = client.post(base, json=intake.model_dump())
        assert accepted.status_code == 202
        assert accepted.json()["configuration"]["profile"] == "advanced-research"
        location = accepted.headers["Location"]
        for _ in range(300):
            status = client.get(location).json()
            if status["state"] in {"completed", "failed"}:
                break
            sleep(.05)
        assert status["state"] == "completed"
        assert status["execution_mode"] == "local"
        assert client.get(location+"/report").json()["reproducibility"]["upstream_mode"] == "local"
        assert client.get(location+"/patient-report").json()["urgent_warning"]
        assert client.get(location+"/patient-report/pdf").content.startswith(b"%PDF")
        assert client.post(base, json=intake.model_dump()).status_code == 503
        with pytest.raises(FileExistsError):
            pilot.run(intake, uuid4())


def test_local_route_and_proposal_fail_closed(tmp_path, evidence):
    intake = intake_for("L2")
    path, digest = _approval(tmp_path, intake, status="proposal_only")
    assert not local_patient.LocalPatientPilot(path, digest).available()
    with TestClient(create_app(ApiSettings()), base_url="http://127.0.0.1") as client:
        assert client.get("/api/v1/capabilities").json()["local_patient_available"] is False
        assert client.post("/api/v1/patient-assessments/local", json=intake.model_dump()).status_code == 503
        assert client.post("/api/v1/runs", json={"execution_mode": "local"}).status_code == 422


def test_candidate_differential_support_and_abstention():
    from pydantic import ValidationError
    from app.schemas import LocalEvidenceSpecialistOutput

    fields = {"specialist": "Pulmonology", "assessment": "Uncertain.", "risk_level": "UNCERTAIN",
              "rationale": "More data needed.", "possible_conditions": [], "supporting_findings": [],
              "missing_information": ["Clarify severity."], "differential_status": "insufficient"}
    assert LocalEvidenceSpecialistOutput.model_validate(fields).differential_status == "insufficient"
    for changes in ({"missing_information": []}, {"possible_conditions": ["Tentative hypothesis"]},
                    {"differential_status": "tentative"}, {"differential_status": "evidence_supported",
                                                         "possible_conditions": ["Tentative hypothesis"]}):
        with pytest.raises(ValidationError):
            LocalEvidenceSpecialistOutput.model_validate({**fields, **changes})


def test_candidate_packing_preserves_l1_clinical_items_and_evidence():
    from types import SimpleNamespace
    from app.consensus.schemas import ConsensusOutput
    from app.consensus.workflow import _pack, COMPACT_SYNTHESIS_PROMPT, SYNTHESIS_PROMPT, synthesis_payload

    root = Path(".medagentx/phase13a-4-L1")
    if not (root / "workflow.json").is_file():
        pytest.skip("The private L1 checkpoint is unavailable.")
    stored = json.loads((root / "workflow.json").read_text())
    planner = RoutedPlannerOutput.model_validate(stored["planner_output"])
    evidence = ConsensusOutput.model_validate(stored["consensus_output"])
    data = SimpleNamespace(patient_case=stored["patient_case"], planner=planner, assessments=[
        SimpleNamespace(specialist=role, assessment=assessment, tasks=planner.tasks_for(role))
        for role, assessment in stored["specialist_outputs"].items()
    ])
    original = _pack(SYNTHESIS_PROMPT, synthesis_payload(data, evidence), 16384)
    expected = next(r for r in json.loads((root/"invocations.json").read_text()) if r["stage"]=="consensus")
    assert sha256(original.encode()).hexdigest() == expected["rendered_application_prompt_sha256"]
    compact = synthesis_payload(data, evidence, optimized=True)
    assert _pack(COMPACT_SYNTHESIS_PROMPT, compact, 16384)
    assert {item["id"]: item["text"] for item in compact["items"]} == {item.id:item.text for item in evidence.items}
    assert set(compact["sources"]) == {item.evidence_id for item in evidence.evidence}
    assert compact["issues"] == [item.model_dump() for item in evidence.issues]
    assert compact["reported_risks"] == evidence.reported_risks
    assert len(_pack(COMPACT_SYNTHESIS_PROMPT, compact, 16384)) < len(original)


@pytest.mark.parametrize("hard_timeout", [True, False])
def test_candidate_consensus_failure_and_critic(evidence, hard_timeout):
    from app.report.patient import patient_report
    from app.report.pdf import render_patient_pdf

    retrieval, graph = evidence
    intake = intake_for("L2")
    roles = ("Cardiology", "Neurology")
    stages = []

    def controlled(request):
        stages.append(request.stage)
        if request.stage == "consensus":
            if hard_timeout:
                raise LocalModelError("local_timeout")
            return ModelResponse({"unexpected": True})
        reply = _fixture(request, "full", roles)
        if request.stage in roles:
            reply.payload["differential_status"] = "tentative"
        return reply

    result = run_planner(intake.case_text(), invoker=controlled, local_provider=True, optimize_local=True,
        settings=Settings(planner_model=local_llm.MODEL, run_budget=900, max_attempts=1),
        retrieval=retrieval, knowledge_graph=graph, consensus=local_patient.ConsensusConfig(mode="adaptive", timeout_seconds=180),
        critic=local_patient.CriticConfig(mode="refine", timeout_seconds=180), report=True)
    metadata, report = result["metadata"], result["report"]
    assert set(result["specialist_outputs"]) == set(roles)
    assert metadata["consensus"]["fallback"]
    assert report.validation_status == "passed"
    assert metadata["critic"]["structural_validation"] == "passed"
    assert report.reproducibility.model_settings["local_stages"]["Cardiology"]["differential_status"] == "tentative"
    if hard_timeout:
        assert metadata["consensus"]["budget_status"] == "expired"
        assert "critic_answer" not in stages
        assert metadata["stages"]["critic_answer"]["reason"] == "local_upstream_unavailable"
        assert not metadata["critic"]["verdict_counts"]
        assert report.status == "degraded"
    else:
        assert {"critic_answer", "critic_compare"} <= set(stages)
        assert metadata["critic"]["verdict_counts"]["insufficient"] > 0
    patient = patient_report(report, intake, datetime.now(timezone.utc))
    assert patient.urgent_warning
    assert render_patient_pdf(patient).startswith(b"%PDF")


def test_candidate_reserves_time_before_dispatch():
    calls = ModelCalls(Settings(planner_model=local_llm.MODEL, request_timeout=240),
        lambda _: pytest.fail("The reserved downstream time was used for the Planner."),
        194, clock=lambda: 0, local=True, optimize_local=True)
    assert calls.invoke("planner","toy","toy",RoutedPlannerOutput) == (None,"deadline")
    assert calls.stages["planner"]["attempt_count"] == 0


def test_candidate_patient_projection_hides_uncited_graph_and_explains_missing_differential():
    import shutil
    from subprocess import check_output
    from app.report.patient import patient_report
    from app.report.pdf import render_patient_pdf
    from app.report.schemas import ClinicalReport

    path = Path(".medagentx/phase13a-4-L1/report.json")
    if not path.exists():
        pytest.skip("The private L1 report is unavailable.")
    archived = ClinicalReport.model_validate_json(path.read_bytes())
    settings = {**archived.reproducibility.model_settings, "local_policy": "medagentx-local-qwen3-advanced-v2"}
    projected = archived.model_copy(update={"reproducibility": archived.reproducibility.model_copy(
        update={"model_settings": settings})})
    patient = patient_report(projected, intake_for("L1"), datetime.now(timezone.utc))
    assert patient.sections["Possible medical conditions"] == ["No validated possible-condition assessment is available."]
    assert "No validated differential assessment is available." in patient.sections["Overall integrated clinical assessment"]
    assert "The assessment did not complete its clinical evidence review." in patient.sections["Overall integrated clinical assessment"]
    assert all(not value.startswith("PrimeKG association:") for value in patient.sections["Medical references and limitations"])
    renderer = shutil.which("pdftotext")
    if renderer:
        text = check_output([renderer, "-", "-"], input=render_patient_pdf(patient)).decode()
        assert "No validated differential assessment is available." in text
        assert "familial dilated cardiomyopathy" not in text


def test_l1_r_proposal_is_distinct_and_cannot_dispatch(evidence, tmp_path):
    intake = intake_for("L1")
    original = local_patient.proposal("L1", intake)
    candidate = local_patient.proposal("L1-R", intake)
    assert candidate["policy"] != original["policy"]
    assert candidate["intake_sha256"] == original["intake_sha256"]
    assert candidate["workflow_seconds"] == original["workflow_seconds"] == 900
    assert candidate["max_dispatches"] == 13 and candidate["max_attempts_per_stage"] == 1
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(candidate))
    path.chmod(0o600)
    pilot = local_patient.LocalPatientPilot(path, sha256(path.read_bytes()).hexdigest())
    assert not pilot.available()
    with pytest.raises(ValueError, match="No local pilot authorization"):
        pilot.validate(intake)


@pytest.mark.parametrize("invalid_reference", [False, True])
def test_compact_local_controlled_workflow_maps_and_checks_citations(evidence, invalid_reference):
    from app.local_wire import CompactSpecialistOutput, VERSION

    def invoke(request):
        if request.schema is not CompactSpecialistOutput:
            return _fixture(request, "full", ("Pulmonology",))
        label = "References (JSON array): "
        ids = [entry["evidence_id"] for entry in json.loads(request.prompt.partition(label)[2].splitlines()[0])]
        assert ids
        reference = "ev-" + "0" * 24 if invalid_reference else ids[0]
        return ModelResponse({"role": "Pulmonology", "summary": "Controlled assessment is provisional.",
                              "rationale": "The registered material does not settle attribution.", "risk": "UNCERTAIN",
                              "status": "tentative", "possibilities": [{"text": "A fixture possibility", "refs": [reference]}],
                              "findings": [{"text": "Wheezing was reported", "refs": []}],
                              "gaps": ["Clarify timing"], "limits": ["Review the scope of the references"]})

    text, graph = evidence
    result = run_planner(intake_for("L1").case_text(), invoker=invoke, local_provider=True, optimize_local=True,
                         compact_local=True, settings=Settings(planner_model=local_llm.MODEL, run_budget=900, max_attempts=1),
                         retrieval=text, knowledge_graph=graph, consensus=local_patient.ConsensusConfig(mode="adaptive"),
                         report=True)
    report = result["report"]
    assert report.validation_status == "passed"
    assert report.reproducibility.model_settings["local_wire"] == VERSION
    if invalid_reference:
        assert report.status == "failed_upstream"
        assert report.reproducibility.model_settings["assessment_progress"]["evidence_returned"]
        assert result["metadata"]["stages"]["Pulmonology"]["reason"] == "validation"
    else:
        assert result["specialist_outputs"]["Pulmonology"].differential_status == "tentative"
        assert report.reproducibility.model_settings["assessment_progress"]["specialist_outputs_validated"] == 1


def _d1_approval(tmp_path, intake, **changes):
    data = local_patient.proposal("D1", intake)
    data.update(status="authorized", private_local_evidence_approved=True,
                expires_at=(datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat())
    data.update(changes)
    path = tmp_path / "controlled-d1-approval.json"
    path.write_text(json.dumps(data))
    path.chmod(0o600)
    return path, sha256(path.read_bytes()).hexdigest()


def test_d1_proposal_binds_original_case_and_contract(evidence):
    from app.api.schemas import PROFILES
    from app.schemas import EvidenceSpecialistOutput, RoutedPlannerOutput

    intake = intake_for("L1")
    draft = local_patient.proposal("D1", intake)
    assert draft["status"] == "proposal_only"
    assert draft["workflow_options"] == PROFILES["evidence-grounded"].model_dump()
    assert draft["profile"] == "evidence-grounded"
    assert draft["max_dispatches"] == 6
    assert draft["workflow_seconds"] == 900 and draft["request_seconds"] == 240
    assert draft["max_attempts_per_stage"] == 1 and draft["optimized"] is False
    assert draft["specialist_output_cap"] == 1024
    assert draft["policy"] == local_patient.DEMONSTRATION_POLICY
    assert draft["response_contract"] == "legacy-l1"
    assert "response_policy_sha256" not in draft
    assert set(draft["schema_sha256"]) == {EvidenceSpecialistOutput.__name__, RoutedPlannerOutput.__name__}
    assert draft["minimum_available_kib"] == local_llm.LocalLimits().minimum_available_kib
    assert draft["gpu_layers"] == 0
    with pytest.raises(ValueError, match="outside"):
        local_patient.proposal("D1", intake_for("L2"))


@pytest.mark.parametrize("changes", [
    {"profile": "advanced-research"},
    {"workflow_options": {"profile": "evidence-grounded", "retrieval": "combined",
                          "consensus": "adaptive", "critic": "refine"}},
    {"max_dispatches": 7},
    {"max_attempts_per_stage": True},
    {"workflow_seconds": 901},
    {"minimum_available_kib": 1},
    {"response_contract": "compact"},
    {"expires_at": "2000-01-01T00:00:00+00:00"},
])
def test_d1_rejects_invalid_bindings(monkeypatch, tmp_path, evidence, changes):
    monkeypatch.setattr(local_patient, "INSTALL", tmp_path)
    intake = intake_for("L1")
    path, digest = _d1_approval(tmp_path, intake, **changes)
    pilot = local_patient.LocalPatientPilot(path, digest,
        runtime_factory=lambda _: pytest.fail("Invalid approval reached runtime"))
    assert not pilot.available()
    with pytest.raises(ValueError):
        pilot.validate(intake)
    assert not (tmp_path / f"{digest}.used").exists()


def test_d1_controlled_api_evidence_grounded_profile(monkeypatch, tmp_path, evidence):
    from app.schemas import EvidenceSpecialistOutput

    monkeypatch.setattr(local_patient, "INSTALL", tmp_path)
    intake = intake_for("L1")
    path, digest = _d1_approval(tmp_path, intake)
    routed_roles = ("Pulmonology", "GeneralMedicine")
    captured = []

    class D1Controlled(ControlledLocal):
        def __call__(self, request):
            if request.stage in self.roles:
                assert request.schema is EvidenceSpecialistOutput
                assert request.timeout <= 240
            assert request.stage == "planner" or request.stage in self.roles
            return super().__call__(request)

    worker = D1Controlled(routed_roles)
    def factory(limits):
        captured.append(limits)
        return nullcontext(worker)

    pilot = local_patient.LocalPatientPilot(path, digest, runtime_factory=factory)
    with TestClient(create_app(ApiSettings(max_concurrent_runs=1, max_queued_runs=0,
                                           max_model_attempts=6), local_patient=pilot),
                    base_url="http://127.0.0.1") as client:
        base = "/api/v1/patient-assessments/local"
        assert client.get("/api/v1/capabilities").json()["local_patient_available"]
        changed = intake.model_copy(update={"warning_signs": True})
        assert client.post(base, json=changed.model_dump()).status_code == 403
        accepted = client.post(base, json=intake.model_dump())
        assert accepted.status_code == 202
        assert accepted.json()["configuration"] == {
            "profile":"evidence-grounded", "retrieval":"combined",
            "consensus":"deterministic", "critic":"deterministic",
        }
        assert accepted.json()["estimated_max_model_attempts"] == 6
        location = accepted.headers["Location"]
        for _ in range(300):
            status = client.get(location).json()
            if status["state"] in {"completed", "failed"}:
                break
            sleep(.05)
        assert status["state"] == "completed", status
        assert status["workflow"]["model_attempt_count"] == 3
        assert status["workflow"]["retry_count"] == 0
        assert worker.stages == ["planner", *routed_roles]
        assert captured == [replace(local_llm.LocalLimits(), calls=6)]
        report = client.get(location + "/report").json()
        assert report["validation_status"] == "passed"
        assert report["reproducibility"]["upstream_mode"] == "local"
        assert report["execution"]["consensus_mode"] == "deterministic"
        assert report["execution"]["critic_mode"] == "deterministic"
        assert report["consensus"]["method"] == "deterministic"
        assert report["critic"]["structural_status"] == "passed"
        assert report["critic"]["semantic_performed"] is False
        assert report["critic"]["coverage"]["checked"] == 0
        assert {source["modality"] for source in report["evidence"].values()} == {"text", "graph"}
        assert any(values[0] and values[1] for values in worker.evidence.values())
        patient = client.get(location + "/patient-report").json()
        assert "Medical claims remain semantically unverified" in patient["notice"]
        assert client.get(location + "/patient-report/pdf").content.startswith(b"%PDF")
        assert client.post(base, json=intake.model_dump()).status_code == 503
        with pytest.raises(FileExistsError):
            pilot.run(intake, uuid4())


def test_d1_server_limit_rejects_submission(monkeypatch, tmp_path, evidence):
    monkeypatch.setattr(local_patient, "INSTALL", tmp_path)
    intake = intake_for("L1")
    path, digest = _d1_approval(tmp_path, intake)
    pilot = local_patient.LocalPatientPilot(path, digest,
        runtime_factory=lambda _: pytest.fail("Server invocation limit bypassed"))
    with TestClient(create_app(ApiSettings(max_model_attempts=5), local_patient=pilot),
                    base_url="http://127.0.0.1") as client:
        assert not client.get("/api/v1/capabilities").json()["local_patient_available"]
        assert client.post("/api/v1/patient-assessments/local", json=intake.model_dump()).status_code == 503
    assert not (tmp_path / f"{digest}.used").exists()


def test_d1_legacy_runtime_specialist_output_cap(monkeypatch):
    from types import SimpleNamespace
    from app.schemas import EvidenceSpecialistOutput

    runtime = local_llm.LocalRuntime(replace(local_llm.LocalLimits(), calls=6), optimized=False)
    monkeypatch.setattr(runtime, "generate", lambda *args, **kwargs: args)
    request = SimpleNamespace(model=local_llm.MODEL, wire_guard=None, stage="Pulmonology",
                              prompt="Controlled test", schema=EvidenceSpecialistOutput,
                              timeout=240, max_output_tokens=None)
    assert runtime(request)[2:] == (1024, 240)


@pytest.mark.parametrize(("stage", "role"), [
    ("D2", "Cardiology"), ("D3", "Neurology"), ("D4", "Gastroenterology"),
])
def test_additional_demonstration_scope(monkeypatch, tmp_path, evidence, stage, role):
    from app.api.schemas import PROFILES
    from app.report.patient import chest_and_breathing
    from app.schemas import EvidenceSpecialistOutput

    intake = local_patient.LocalPatientPilot.expected_intake(stage)
    assert intake.warning_signs is True and not chest_and_breathing(intake.case_text())
    draft = local_patient.proposal(stage, intake)
    assert draft["status"] == "proposal_only"
    assert draft["workflow_options"] == PROFILES["evidence-grounded"].model_dump()
    assert draft["max_dispatches"] == 6 and draft["max_attempts_per_stage"] == 1
    assert draft["request_seconds"] == 240 and draft["workflow_seconds"] == 900
    assert draft["optimized"] is False and draft["specialist_output_cap"] == 1024
    assert draft["intake_sha256"] == local_patient.intake_digest(intake)
    for other in local_patient.DEMONSTRATION_CASES:
        if other != stage:
            with pytest.raises(ValueError, match="outside"):
                local_patient.proposal(stage, local_patient.LocalPatientPilot.expected_intake(other))
    monkeypatch.setattr(local_patient, "INSTALL", tmp_path)
    path = tmp_path / "controlled-approval.json"
    approved = {**draft, "status":"authorized", "private_local_evidence_approved":True,
                "expires_at":(datetime.now(timezone.utc)+timedelta(minutes=10)).isoformat()}
    def write_controlled(**changes):
        path.write_text(json.dumps({**approved, **changes}))
        path.chmod(0o600)
        return sha256(path.read_bytes()).hexdigest()

    class FixtureWorker(ControlledLocal):
        def __call__(self, request):
            assert request.stage in ("planner", role)
            if request.stage == role:
                assert request.schema is EvidenceSpecialistOutput
            return super().__call__(request)

    worker = FixtureWorker((role,))
    limits_seen = []
    def factory(limits):
        limits_seen.append(limits)
        return nullcontext(worker)

    for change in ({"profile":"advanced-research"}, {"max_dispatches":7},
                   {"expires_at":"2000-01-01T00:00:00+00:00"}):
        digest = write_controlled(**change)
        rejected = local_patient.LocalPatientPilot(path,digest,runtime_factory=factory)
        assert not rejected.available()
        with pytest.raises(ValueError):
            rejected.validate(intake)
        assert not (tmp_path/f"{digest}.used").exists()
    digest = write_controlled()
    pilot = local_patient.LocalPatientPilot(path,digest,runtime_factory=factory)
    with TestClient(create_app(ApiSettings(max_model_attempts=6),local_patient=pilot),
                    base_url="http://127.0.0.1") as client:
        base = "/api/v1/patient-assessments/local"
        assert client.get("/api/v1/capabilities").json()["local_patient_available"]
        assert client.post(base,json=intake.model_copy(update={"warning_signs":False}).model_dump()).status_code==403
        response=client.post(base,json=intake.model_dump())
        assert response.status_code==202
        assert response.json()["configuration"]==PROFILES["evidence-grounded"].model_dump()
        assert response.json()["estimated_max_model_attempts"]==6
        location=response.headers["Location"]
        for _ in range(300):
            status=client.get(location).json()
            if status["state"] in {"completed","failed"}:
                break
            sleep(.05)
        assert status["state"]=="completed",status
        assert status["workflow"]["model_attempt_count"]==2
        assert status["workflow"]["retry_count"]==0
        assert limits_seen==[replace(local_llm.LocalLimits(),calls=6)]
        assert worker.stages==["planner",role]
        report=client.get(location+"/report").json()
        assert report["validation_status"]=="passed"
        assert report["execution"]["consensus_mode"]=="deterministic"
        assert report["execution"]["critic_mode"]=="deterministic"
        assert report["critic"]["structural_status"]=="passed"
        assert not report["critic"]["semantic_performed"]
        selected=[s for s in report["specialists"] if s["selected"]]
        assert [s["specialist"] for s in selected]==[role]
        assert selected[0]["status"]=="success"
        text,graph=worker.evidence[role]
        assert text
        supplied={item["evidence_id"] for item in text+graph}
        cited={i for k in ("evidence_supported_conditions","evidence_supported_findings")
               for item in selected[0]["original_assessment"][k] for i in item["evidence_ids"]}
        assert cited and cited<=supplied
        assert client.get(location+"/patient-report").json()["urgent_warning"]
        assert client.get(location+"/patient-report/pdf").content.startswith(b"%PDF")
        assert client.post(base,json=intake.model_dump()).status_code==503
    with pytest.raises(FileExistsError):
        pilot.run(intake,uuid4())


@pytest.mark.parametrize("stage", ["D2","D3","D4"])
def test_demonstration_never_forces_expected_specialist(monkeypatch,tmp_path,evidence,stage):
    from app.report.patient import chest_and_breathing
    intake=local_patient.LocalPatientPilot.expected_intake(stage)
    assert not chest_and_breathing(intake.case_text())
    data=local_patient.proposal(stage,intake)
    data.update(status="authorized",private_local_evidence_approved=True,
                expires_at=(datetime.now(timezone.utc)+timedelta(minutes=10)).isoformat())
    path=tmp_path/"controlled-approval.json"
    path.write_text(json.dumps(data))
    path.chmod(0o600)
    monkeypatch.setattr(local_patient,"INSTALL",tmp_path)
    worker=ControlledLocal(("GeneralMedicine",))
    pilot=local_patient.LocalPatientPilot(path,sha256(path.read_bytes()).hexdigest(),
                                        runtime_factory=lambda _:nullcontext(worker))
    result=pilot.run(intake,uuid4())
    assert result["planner_output"].selected_specialists==["GeneralMedicine"]
    assert worker.stages==["planner","GeneralMedicine"]
