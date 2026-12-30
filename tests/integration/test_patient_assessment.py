from hashlib import sha256
import json
from time import monotonic, sleep

from fastapi.testclient import TestClient

from app.api.config import ApiSettings
from app.api.main import create_app
from app.config import Settings
from app.main import load_sample_cases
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


def test_live_patient_capability_requires_separate_sealed_evidence(monkeypatch):
    monkeypatch.setattr("app.api.workflow.load_settings", lambda: Settings(
        planner_model="gemini-3.5-flash-lite", api_key="local-test-credential"))
    monkeypatch.delenv("MEDAGENTX_PATIENT_EVIDENCE_DIR", raising=False)
    with TestClient(create_app(ApiSettings(enable_patient_demo=True)), base_url="http://127.0.0.1") as client:
        caps = client.get("/api/v1/capabilities").json()
        assert not caps["patient_demo_available"] and caps["execution_modes"] == ["mock"]
        assert client.post("/api/v1/patient-assessments", json=PATIENT).status_code == 503


def test_legacy_patient_proposal_cannot_dispatch(tmp_path, monkeypatch):
    import pytest
    from app.api import patient_live
    from app.report.patient import PatientIntake

    intake_file = tmp_path / "intake.json"
    intake_file.write_text(json.dumps(PATIENT))
    corpus = tmp_path / "corpus.json"
    corpus.write_text("controlled corpus")
    graph = tmp_path / "graph.sqlite"
    graph.write_bytes(b"controlled graph")
    metadata = patient_live.proposal(intake_file, corpus, graph)
    assert metadata.pop("record_status") == "proposal_only"
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(metadata))
    monkeypatch.setenv("MEDAGENTX_PATIENT_APPROVAL", str(path))
    monkeypatch.setenv("MEDAGENTX_PATIENT_APPROVAL_SHA256", sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        patient_live.load_approval(PatientIntake.model_validate(PATIENT).case_text(), tmp_path)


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
            evidence_context = patient["sections"]["Medical references and limitations"]
            assert evidence_context
            assert patient["references"]
            assert all(url.startswith("https://") for url in patient["references"].values())
            retrieved_titles = [title for title in patient["references"]
                                if not title.startswith("American Heart Association · Warning signs")]
            assert not retrieved_titles or any(title in "\n".join(evidence_context) for title in retrieved_titles)
            assert not any("Fixture" in line for line in patient["sections"]["Possible medical conditions"])
            assert client.get(url + "/patient-report/pdf").content.startswith(b"%PDF-")
            research = client.get(url + "/report").json()
            assert research["validation_status"] == "passed"
            if case_id is None:
                assert state["workflow"]["model_attempt_count"] == 0
                assert patient["sections"]["Possible medical conditions"] == [
                    "No validated possible-condition assessment is available."
                ]
                assert patient["sections"]["Medical references and limitations"]
                integrated = " ".join(patient["sections"]["Overall integrated clinical assessment"]).casefold()
                assert "a complete assessment is not available for the information provided" in integrated
                assert "No validated possible-condition assessment is available." in " ".join(
                    patient["sections"]["Possible medical conditions"]
                )
                assert "a complete assessment is not available" in patient["assessment_status"].casefold()
            elif case_id in {"case_003", "case_059"}:
                assert patient["urgent_warning"] == EMERGENCY
                assert "Cardiology" in research["planner"]["selected_specialists"]
            if not replay and case_id is not None:
                assert research["critic"]["coverage"]["verdict_counts"].get("supported", 0) == 0
        changed = {**CASE_FIELDS["case_002"], "duration": "Three days", "synthetic": True}
        response = client.post("/api/v1/patient-assessments/offline?replay=true", json=changed)
        assert response.status_code == 422
        assert response.json()["code"] == "offline_replay_not_available"
