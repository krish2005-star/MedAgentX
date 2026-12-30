"""Authenticated custom local demo path with inert responses and no model runtime."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import time

import pytest
from fastapi.testclient import TestClient

from app import local_patient, local_llm
from app.api.config import ApiSettings
from app.api.main import create_app
from app.gemini import ModelResponse
from app.report.demo import _fixture
from app.report.patient import PatientIntake, PatientReport
from app.report.schemas import ClinicalReport
from app.schemas import LocalStructuredSpecialistOutput

pytestmark = pytest.mark.integration
PORTAL = "/api/v1/portal"


class ControlledWorker:
    def __init__(self):
        self.stages = []
        self.closed = False

    def __call__(self, request):
        self.stages.append(request.stage)
        if request.stage in ("GeneralMedicine", "reassessment_1_GeneralMedicine"):
            assert request.schema is LocalStructuredSpecialistOutput
            payload = LocalStructuredSpecialistOutput(
                specialist="GeneralMedicine",
                assessment="A digestive explanation may contribute to the reported after-meal nausea and intermittent abdominal discomfort.",
                rationale="These reported symptoms can be considered together, but the available information does not establish a cause.",
                risk_level="UNCERTAIN", differential_status="tentative",
                conditions=[{"condition_id": "c1",
                    "name": "A digestive explanation for the reported after-meal nausea and intermittent abdominal discomfort",
                    "reasoning": "The reported symptoms may be related, but do not establish a cause.",
                    "support_status": "tentative", "evidence_ids": []}],
                supporting_findings=["Nausea after meals", "Intermittent abdominal discomfort"],
                evidence_supported_findings=[],
                missing_information=["No physical examination findings were supplied.",
                                     "No investigation results were supplied."],
                limitations=[],
            ).model_dump(mode="json")
        else:
            fixture_stage = (
                "consensus" if request.stage == "consensus_reassessment_1"
                else request.stage.removeprefix("critic_reverification_")
            )
            payload = _fixture(replace(request, stage=fixture_stage), "full", ("GeneralMedicine",)).payload
        return ModelResponse(payload, usage={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
                             revision=local_llm.MODEL_REVISION, finish_reason="STOP")

    def provenance(self):
        return {"model_sha256": local_llm.MODEL_SHA, "mode": "controlled_test", "dispatches": len(self.stages)}

    def cancel(self):
        self.closed = True


class ControlledRuntime:
    def __init__(self, worker):
        self.worker = worker

    def __enter__(self):
        return self.worker

    def __exit__(self, *_exc):
        self.worker.closed = True


def test_authenticated_custom_local_assessment_persists_report_and_pdf(monkeypatch, tmp_path):
    # Controlled bindings and worker keep this test offline and avoid loading retrieval/model assets.
    monkeypatch.setattr(local_patient, "evidence_config", lambda: (None, None))
    monkeypatch.setattr(local_patient, "evidence_fingerprints", lambda *_: {
        "text_sha256": "1" * 64, "graph_sha256": "2" * 64,
        "bge_index_sha256": "3" * 64, "bge_model": {"revision": "controlled"},
    })
    monkeypatch.setattr("app.local_patient.source_fingerprint", lambda: "4" * 64)
    install = tmp_path / "install"
    install.mkdir(mode=0o700)
    install.chmod(0o700)
    monkeypatch.setattr(local_patient, "INSTALL", install)
    intake = PatientIntake.model_validate({"synthetic": True,
        "chief_complaint": "Fictional intermittent abdominal discomfort.",
        "symptoms": "Fictional nausea after meals."})
    draft = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake)
    approval = {**draft, "status": "authorized", "private_local_evidence_approved": True,
                "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()}
    approval_path = tmp_path / "controlled-approval.json"
    approval_path.write_text(json.dumps(approval, sort_keys=True), encoding="utf-8")
    approval_path.chmod(0o600)
    digest = sha256(approval_path.read_bytes()).hexdigest()
    worker = ControlledWorker()
    limits = []
    pilot = local_patient.LocalPatientPilot(approval_path, digest,
        runtime_factory=lambda value: (limits.append(value) or ControlledRuntime(worker)))
    settings = ApiSettings(max_concurrent_runs=1, max_queued_runs=0, max_model_attempts=17,
                           enable_live=False, enable_patient_demo=False)
    app = create_app(settings,
                     local_patient=pilot, portal_root=tmp_path / "portal")

    with TestClient(app, base_url="http://127.0.0.1") as client:
        registered = client.post(PORTAL + "/register", json={
            "name": "Synthetic Demo", "email": "custom-demo@example.test",
            "password": "synthetic-password-1",
        })
        assert registered.status_code == 201
        assert app.state.workflow.settings.enable_live is False
        assert app.state.workflow.settings.enable_patient_demo is False
        assert client.get(PORTAL + "/assessment-options").json() == {"local_available": True}
        response = client.post(PORTAL + "/assessments", json={"mode": "local", "intake": intake.model_dump()})
        assert response.status_code == 202, response.text
        identifier = response.json()["id"]
        manager = client.app.state.manager
        run_id = next(iter(manager._records))
        for _ in range(200):
            status = manager.status(run_id)
            record_response = client.get(f"{PORTAL}/records/{identifier}")
            record = record_response.json()
            if status.state in {"completed", "failed"} and record.get("state") != "pending":
                break
            time.sleep(0.01)
        assert status.state == "completed", (
            f"Controlled assessment ended with state={status.state}, "
            f"error_code={status.error_code}, portal_record={record}"
        )
        assert status.error_code is None and status.report_available is True
        assert record["state"] in {"complete", "degraded"}
        canonical_report = ClinicalReport.model_validate(manager.report(run_id).model_dump(mode="json"))
        assert canonical_report.validation_status == "passed"
        assert canonical_report.reproducibility.model_settings["specialist_response_contract"] == (
            "local-structured-differential-v2"
        )
        assert canonical_report.reproducibility.model_settings["specialist_differential_statuses"] == {
                "GeneralMedicine": "tentative",
                "reassessment_1_GeneralMedicine": "tentative",
        }
        possibility = "A digestive explanation for the reported after-meal nausea and intermittent abdominal discomfort"
        assert any(canonical_report.claims[item].original.text == possibility
                   for item in canonical_report.hypothesis_ids)
        assert manager._records[run_id].intake == intake
        report_response = client.get(f"{PORTAL}/records/{identifier}/report")
        assert report_response.status_code == 200, report_response.text
        patient_report = PatientReport.model_validate(report_response.json())
        assert patient_report.assessment_status
        assert patient_report.notice and "bounded semantic" in patient_report.notice
        assert canonical_report.critic.semantic_performed is True
        assert canonical_report.critic.coverage.checked > 0
        assert any(view.original.text == possibility and view.finding is not None
                   and view.finding.verdict == "insufficient"
                   for view in canonical_report.claims.values())
        assert app.state.manager.patient_report(run_id) == patient_report
        assert any(possibility in line for line in patient_report.sections["Possible medical conditions"])
        assert pilot.expected_intake(local_patient.CUSTOM_DEMONSTRATION_STAGE, approval) == intake
        pdf_bytes = client.get(f"{PORTAL}/records/{identifier}/pdf").content
        assert (pdf_bytes.startswith(b"%PDF-") and b"/Type /Page" in pdf_bytes
                and b"startxref" in pdf_bytes and pdf_bytes.rstrip().endswith(b"%%EOF"))
        import shutil
        from subprocess import check_output
        if shutil.which("pdftotext"):
            pdf_text = check_output(["pdftotext", "-", "-"], input=pdf_bytes).decode()
            normalized_pdf = " ".join(pdf_text.split())
            assert possibility in normalized_pdf and "not diagnoses" in normalized_pdf.casefold()
        assert any(item["id"] == identifier and item["kind"] == "assessment"
                   for item in client.get(PORTAL + "/records").json())
        replay = client.post(PORTAL + "/assessments", json={"mode": "local", "intake": intake.model_dump()})
        assert replay.status_code == 503
        assert not pilot.available()
        auth = dict(client.cookies)

    with TestClient(create_app(ApiSettings(max_concurrent_runs=1, max_queued_runs=0, max_model_attempts=9),
                               portal_root=tmp_path / "portal"),
                    base_url="http://127.0.0.1", cookies=auth) as reopened:
        assert reopened.get(f"{PORTAL}/records/{identifier}/report").status_code == 200
        persisted_patient_report = PatientReport.model_validate(
            reopened.get(f"{PORTAL}/records/{identifier}/report").json()
        )
        assert persisted_patient_report == patient_report
        persisted_pdf = reopened.get(f"{PORTAL}/records/{identifier}/pdf").content
        assert (persisted_pdf.startswith(b"%PDF-") and b"/Type /Page" in persisted_pdf
                and b"startxref" in persisted_pdf and persisted_pdf.rstrip().endswith(b"%%EOF"))
        reopened.cookies.clear()
        assert reopened.post(PORTAL + "/register", json={
            "name": "Other Synthetic", "email": "other-demo@example.test",
            "password": "synthetic-password-2",
        }).status_code == 201
        assert reopened.get(f"{PORTAL}/records/{identifier}/report").status_code == 404
        assert reopened.get(f"{PORTAL}/records/{identifier}/pdf").status_code == 404
        assert worker.stages == [
            "planner", "GeneralMedicine", "consensus", "critic_answer", "critic_compare",
            "reassessment_1_GeneralMedicine", "consensus_reassessment_1",
            "critic_reverification_critic_answer", "critic_reverification_critic_compare",
        ]
        refinement = canonical_report.reproducibility.model_settings["refinement"]
        assert refinement["outcome"]["status"] == "complete"
        assert refinement["reassessed_specialists"]["GeneralMedicine"]
        assert refinement["revised_consensus"] and refinement["reverification_critic"]
        assert worker.provenance()["mode"] == "controlled_test"
        assert len(limits) == 1
        assert limits[0].calls == 17
        assert limits[0].workflow_input == 208_896
        assert limits[0].workflow_output == 20_224
        assert not any("approval" in path.casefold() or "proposal" in path.casefold()
                       for path in app.openapi()["paths"])

    assert pilot._worker is None
    assert worker.closed
    assert (local_patient.INSTALL / f"{digest}.used").exists()
