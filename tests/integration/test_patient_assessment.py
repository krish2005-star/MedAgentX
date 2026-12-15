from contextlib import contextmanager
from hashlib import sha256
import json
from time import monotonic, sleep

from fastapi.testclient import TestClient

from app.api.config import ApiSettings
from app.api.main import create_app
from app.api.patient_live import CEILING
from app.config import Settings
from app.main import load_sample_cases
from app.report.demo import _fixture
from app.report.patient import EMERGENCY, safety_warning

PATIENT = {"age": 59, "chief_complaint": "Chest pressure and abdominal discomfort",
           "symptoms": "Shortness of breath on a brisk walk", "duration": "Since yesterday",
           "synthetic": True}


def test_safety_check_is_local_and_custom_assessment_disabled_by_default():
    with TestClient(create_app(ApiSettings()), base_url="http://127.0.0.1") as client:
        assert client.post("/api/v1/patient-assessments/safety", json=PATIENT).json() == {"urgent_warning": EMERGENCY}
        assert client.post("/api/v1/patient-assessments", json=PATIENT).status_code == 503
        for invalid in ({"synthetic": False}, {"age": -1}, {"retrieval": "none"}, {"chief_complaint": "", "symptoms": ""}):
            assert client.post("/api/v1/patient-assessments", json={**PATIENT, **invalid}).status_code == 422
        assert safety_warning(load_sample_cases()[2]["patient_case"]) == EMERGENCY


def test_custom_intake_advanced_policy_pdf_and_research_output(monkeypatch):
    from app.api import patient_live, workflow

    stages = []

    def load_settings():
        return Settings(planner_model="gemini-3.5-flash-lite", api_key="local-test-credential")

    def approval(text, assets):
        assert text.startswith("Age: 59\nChief complaints:")
        assert text.endswith("Duration: Since yesterday")
        assert "Allergies" not in text
        assert all(len(fingerprint) == 64 for fingerprint in assets.values())
        return object(), sha256(text.encode()).hexdigest()

    @contextmanager
    def offline_invoker(_approval, _hash, settings):
        assert settings.max_attempts == 1

        def invoke(request):
            stages.append(request.stage)
            roles = ("Gastroenterology",) if request.stage == "planner" else ("Gastroenterology", "Cardiology")
            answer = _fixture(request, "full", roles)
            if request.stage == "planner":
                answer.payload["case_summary"] = "Offline controlled response for this new synthetic assessment."
            return answer

        yield invoke, "offline-custom"

    monkeypatch.setattr(workflow, "load_settings", load_settings)
    monkeypatch.setattr(patient_live, "load_approval", approval)
    monkeypatch.setattr(patient_live, "authorized_invoker", offline_invoker)

    with TestClient(create_app(ApiSettings(enable_patient_demo=True)), base_url="http://127.0.0.1") as client:
        caps = client.get("/api/v1/capabilities").json()
        assert caps["patient_demo_available"] and caps["execution_modes"] == ["mock"]
        receipt = client.post("/api/v1/patient-assessments", json=PATIENT)
        assert receipt.status_code == 202, receipt.json()
        assert receipt.json()["estimated_max_model_attempts"] == CEILING
        assert receipt.json()["configuration"] == {"profile": "advanced-research", "retrieval": "combined",
                                                   "consensus": "adaptive", "critic": "refine"}
        url = receipt.headers["Location"]
        until = monotonic() + 5
        while monotonic() < until:
            state = client.get(url).json()
            if state["state"] in {"completed", "failed"}:
                break
            sleep(.02)
        assert state["report_available"], state
        result = client.get(url + "/patient-report").json()
        assert result["urgent_warning"] == EMERGENCY
        assert result["facts"]["Age"] == "59"
        assert "Allergies" not in result["facts"]
        assert "Allergies was not provided." in result["sections"]["Missing information"]
        assert "run_id" not in json.dumps(result)
        assert result["sections"]["Clinical summary"] == ["Offline controlled response for this new synthetic assessment."]
        assert "Cardiology" in stages and stages[0] == "planner"
        assert "critic_compare" in stages
        assert len(stages) <= CEILING
        research = client.get(url + "/report").json()
        assert research["planner"]["selected_specialists"] == ["Gastroenterology", "Cardiology"]
        assert research["reproducibility"]["enabled_modalities"] == ["text", "graph"]
        assert research["execution"]["critic_mode"] == "refine"
        pdf = client.get(url + "/patient-report/pdf")
        assert pdf.headers["content-type"] == "application/pdf"
        assert pdf.headers["cache-control"] == "no-store"
        assert pdf.content.startswith(b"%PDF-") and b"/Type /Page" in pdf.content


def test_patient_approval_binds_case_and_guarded_dispatch_is_single_use(tmp_path, monkeypatch):
    import httpx
    import pytest
    from time import time

    from app.api import patient_live
    from app.gemini import ModelRequest, ModelResponse
    from app.prompts import PLANNER_PROMPT
    from app.report.patient import PatientIntake
    from app.schemas import RoutedPlannerOutput
    from evaluation.pilot_quota import quota_snapshot
    from evaluation.stage_b_policy import StopPilot

    intake_file = tmp_path / "intake.json"
    intake_file.write_text(json.dumps(PATIENT))
    corpus = tmp_path / "corpus.json"
    corpus.write_text("controlled corpus")
    graph = tmp_path / "graph.sqlite"
    graph.write_bytes(b"controlled graph")
    intake = PatientIntake.model_validate(PATIENT)
    metadata = patient_live.proposal(intake_file, corpus, graph)
    assert metadata.pop("record_status") == "proposal_only"
    metadata.update(
        quota=quota_snapshot(0, CEILING), rpm=10, verified_at_epoch=int(time()),
        rights_review="offline test", pricing_review="offline test", provider_bounds_review="offline test",
        other_traffic_paused=True, approved_revisions=["test-revision"],
        limits={"request_input": 20_000, "request_output": 2048, "workflow_input": 240_000,
                "workflow_output": 27_000, "experiment_tokens": 267_000, "input_tpm": 250_000,
                "input_rate_nanos": 300, "output_rate_nanos": 2500, "spending_nanos": 150_000_000,
                "currency": "USD", "tokens_per_wire_byte_upper": 1, "hidden_input_tokens_upper": 512},
    )
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(metadata))
    monkeypatch.setenv("MEDAGENTX_PATIENT_APPROVAL", str(path))
    monkeypatch.setenv("MEDAGENTX_PATIENT_APPROVAL_SHA256", sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(patient_live, "PILOT_DIRECTORY", tmp_path / "pilot")
    monkeypatch.setattr(patient_live, "QUOTA_DATABASE", tmp_path / "quota.sqlite")
    assets = patient_live.assets_for(corpus, graph)
    with pytest.raises(ValueError, match="invalid or expired"):
        patient_live.load_approval(intake.case_text() + "\nEdited", assets)
    approval, fingerprint = patient_live.load_approval(intake.case_text(), assets)
    dispatched = []

    class OfflineTransport:
        def __init__(self, _key, *, guarded):
            assert guarded

        def __call__(self, request):
            request.wire_guard(httpx.Request(
                "POST", f"https://generativelanguage.googleapis.com/v1beta/models/{request.model}:generateContent",
                json={"contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
                      "safetySettings": [], "generationConfig": {
                          "responseMimeType": "application/json", "maxOutputTokens": request.max_output_tokens,
                          "responseJsonSchema": request.schema.model_json_schema()}}))
            dispatched.append(request.stage)
            return ModelResponse({}, revision="test-revision")

        def close(self):
            pass

    monkeypatch.setattr(patient_live, "GeminiTransport", OfflineTransport)
    settings = Settings(planner_model="gemini-3.5-flash-lite", api_key="local-test-credential")
    with patient_live.authorized_invoker(approval, fingerprint, settings) as (invoke, scope):
        invoke(ModelRequest("planner", settings.planner_model, None, RoutedPlannerOutput, 30,
                            PLANNER_PROMPT.format(patient_case=intake.case_text()),
                            sha256(PLANNER_PROMPT.encode()).hexdigest(), scope))
    assert dispatched == ["planner"]
    with pytest.raises(StopPilot, match="already_claimed"), patient_live.authorized_invoker(approval, fingerprint, settings):
        pytest.fail("The same approval must not dispatch twice.")


def test_offline_patient_prepared_replay_and_unmatched(monkeypatch):
    from app.api import patient_live
    from app.report.patient_demo import CASE_FIELDS

    def deny(*_args, **_kwargs):
        raise AssertionError("Offline assessment cannot enter the live transport.")

    monkeypatch.setattr(patient_live, "authorized_invoker", deny)
    monkeypatch.setattr("app.state.GeminiTransport", deny)
    with TestClient(create_app(ApiSettings()), base_url="http://127.0.0.1") as client:
        for case_id, fields, replay, result_kind in (
            ("case_001", CASE_FIELDS["case_001"], False, "Prepared synthetic"),
            ("case_002", CASE_FIELDS["case_002"], True, "Historical model response replayed"),
            ("case_003", CASE_FIELDS["case_003"], False, "Prepared synthetic"),
            ("case_059", CASE_FIELDS["case_059"], False, "Prepared synthetic"),
            (None, {**CASE_FIELDS["case_059"], "duration": "Three days"}, False, "Limited intake"),
        ):
            receipt = client.post("/api/v1/patient-assessments/offline", json={**fields, "synthetic": True},
                                  params={"replay": replay})
            assert receipt.status_code == 202
            assert receipt.json()["estimated_max_model_attempts"] == 0
            assert receipt.json()["configuration"]["profile"] == "advanced-research"
            url = receipt.headers["Location"]
            until = monotonic() + 5
            while monotonic() < until:
                state = client.get(url).json()
                if state["state"] in {"completed", "failed"}:
                    break
                sleep(.02)
            assert state["report_available"], state
            patient = client.get(url + "/patient-report").json()
            assert result_kind in patient["notice"]
            assert patient["facts"]["Age"] == str(fields["age"])
            assert patient["references"] and patient["sections"]["Relevant retrieved medical information"]
            assert not any("Fixture" in line for line in patient["sections"]["Possible conditions"])
            assert client.get(url + "/patient-report/pdf").content.startswith(b"%PDF-")
            research = client.get(url + "/report").json()
            assert research["validation_status"] == "passed"
            if case_id is None:
                assert state["workflow"]["model_attempt_count"] == 0
                assert not patient["sections"]["Possible conditions"]
                assert not patient["sections"]["Specialist assessments"]
            elif case_id in {"case_003", "case_059"}:
                assert patient["urgent_warning"] == EMERGENCY
                assert "Cardiology" in research["planner"]["selected_specialists"]
            if not replay and case_id is not None:
                assert research["critic"]["coverage"]["verdict_counts"].get("supported", 0) == 0
        changed = {**CASE_FIELDS["case_002"], "duration": "Three days", "synthetic": True}
        response = client.post("/api/v1/patient-assessments/offline?replay=true", json=changed)
        assert response.status_code == 422
        assert response.json()["code"] == "offline_replay_not_available"
