"""Offline authorization and proposal tests for one-use custom local demos."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

from app import local_patient, local_llm
from app.api.schemas import PROFILES
from app.consensus.local_wire import D_CUSTOM_SYNTHESIS_PROFILE
from app.critic.local_wire import D_CUSTOM_CRITIC_PROFILE, DCustomComparison
from app.consensus.aggregate import HYPOTHESIS_EQUIVALENCE_SHA256, HYPOTHESIS_EQUIVALENCE_POLICY
from app.schemas import LocalEvidenceSpecialistOutput, LocalStructuredSpecialistOutput
from app.report.patient import PatientIntake


def custom_intake(**changes):
    fields = {
        "age": 59,
        "gender": "Female",
        "chief_complaint": "Synthetic intermittent abdominal discomfort.",
        "symptoms": "Synthetic nausea after meals; no actual patient data.",
        "duration": "Three fictional days.",
        "severity": "Mild in this fictional example.",
        "progression": "Unchanged in this fictional example.",
        "conditions": "No fictional history supplied.",
        "medications": "None supplied in the fictional scenario.",
        "allergies": "Unknown in the fictional scenario.",
        "vitals": "Not supplied.",
        "investigations": "Not supplied.",
        "additional": "Synthetic demonstration intake.",
        "warning_signs": False,
        "synthetic": True,
    }
    return PatientIntake.model_validate({**fields, **changes})


def stub_bindings(monkeypatch):
    monkeypatch.setattr(local_patient, "evidence_config", lambda: (object(), object()))
    monkeypatch.setattr(local_patient, "evidence_fingerprints", lambda *_: {
        "text_sha256": "1" * 64, "graph_sha256": "2" * 64,
        "bge_index_sha256": "3" * 64, "bge_model": {"revision": "controlled"},
    })
    monkeypatch.setattr("app.local_patient.source_fingerprint", lambda: "4" * 64)


def general_medicine_response(intake, *, insufficient=False):
    """Return an explicit, schema-valid response for the selected controlled case."""
    if insufficient:
        output = LocalEvidenceSpecialistOutput(
            specialist="GeneralMedicine",
            assessment="The supplied details are too limited to suggest a possible condition.",
            rationale="The intake does not contain enough clinical detail for a defensible possibility.",
            risk_level="UNCERTAIN", differential_status="insufficient", possible_conditions=[],
            supporting_findings=[],
            missing_information=["A more specific description of the symptoms is needed.",
                                 "No physical examination or investigation results were supplied."],
            limitations=[],
        )
    else:
        supplied = intake.case_text().casefold()
        assert "nausea after meals" in supplied and "intermittent abdominal discomfort" in supplied
        output = LocalEvidenceSpecialistOutput(
            specialist="GeneralMedicine",
            assessment="A digestive explanation may contribute to the reported after-meal nausea and intermittent abdominal discomfort.",
            rationale="These reported symptoms can be considered together, but the available information does not establish a cause.",
            risk_level="UNCERTAIN", differential_status="tentative",
            possible_conditions=["A digestive explanation for the reported after-meal nausea and intermittent abdominal discomfort"],
            supporting_findings=["Nausea after meals", "Intermittent abdominal discomfort"],
            missing_information=["No physical examination findings were supplied.",
                                 "No investigation results were supplied."],
            limitations=[],
        )
    conditions = []
    if output.possible_conditions:
        conditions = [{"condition_id": "c1", "name": output.possible_conditions[0],
                       "reasoning": output.rationale, "support_status": output.differential_status,
                       "evidence_ids": []}]
    return LocalStructuredSpecialistOutput(
        specialist=output.specialist, assessment=output.assessment, conditions=conditions,
        supporting_findings=output.supporting_findings, evidence_supported_findings=[],
        missing_information=output.missing_information, risk_level=output.risk_level,
        rationale=output.rationale, limitations=output.limitations,
        differential_status=output.differential_status,
    ).model_dump(mode="json")


def write_approval(tmp_path, intake, *, monkeypatch, changes=None, expired=False):
    data = {**local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake),
            "status": "authorized", "private_local_evidence_approved": True,
            "expires_at": (datetime.now(timezone.utc) +
                           (timedelta(seconds=-1) if expired else timedelta(minutes=10))).isoformat()}
    if changes:
        data.update(changes)
    path = tmp_path / "controlled-custom-approval.json"
    path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    path.chmod(0o600)
    return path, sha256(path.read_bytes()).hexdigest()


def test_custom_proposal_binds_complete_normalized_intake_and_existing_profile(monkeypatch):
    stub_bindings(monkeypatch)
    intake = custom_intake()
    draft = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake)
    assert draft["status"] == "proposal_only"
    assert draft["policy"] == local_patient.CUSTOM_DEMONSTRATION_POLICY
    assert draft["intake_payload"] == intake.model_dump(mode="json")
    assert draft["intake_sha256"] == local_patient.intake_digest(intake)
    assert draft["case_text_sha256"] == sha256(intake.case_text().encode()).hexdigest()
    assert draft["workflow_options"] == PROFILES["evidence-grounded"].model_copy(
        update={"consensus": "single", "critic": "cove"}
    ).model_dump()
    assert draft["max_dispatches"] == 17 and draft["max_attempts_per_stage"] == 1
    assert draft["request_seconds"] == 240 and draft["workflow_seconds"] == 4500
    assert draft["profile"] == "evidence-grounded" and draft["optimized"] is False
    assert draft["response_contract"] == "local-structured-differential-v2"
    assert draft["policy"] == local_patient.CUSTOM_DEMONSTRATION_POLICY
    assert draft["diagnostics_policy"] == local_patient.DIAGNOSTICS_VERSION
    assert draft["capture_raw_synthetic_responses"] is False
    assert draft["diagnostic_max_response_bytes"] == local_patient.DIAGNOSTIC_RESPONSE_BYTES
    assert draft["diagnostic_max_dispatches"] == draft["max_dispatches"] == 17
    assert draft["consensus_profile"] == D_CUSTOM_SYNTHESIS_PROFILE
    assert draft["consensus_mode"] == "single" and draft["consensus_max_provider_attempts"] == 1
    assert draft["model_invocation_ceiling"] == 17 and draft["reserved_downstream_invocations"] == 10
    assert draft["critic_profile"] == D_CUSTOM_CRITIC_PROFILE
    assert draft["critic_mode"] == "cove" and draft["critic_max_provider_attempts"] == 2
    assert draft["hypothesis_equivalence_policy"] == HYPOTHESIS_EQUIVALENCE_POLICY
    assert draft["hypothesis_equivalence_sha256"] == HYPOTHESIS_EQUIVALENCE_SHA256
    assert draft["response_policy_sha256"] and len(draft["response_policy_sha256"]) == 64
    assert set(draft["schema_sha256"]) == {
        "RoutedPlannerOutput", "LocalStructuredSpecialistOutput", "LocalSynthesis", "AnswerBatch",
        "DCustomComparison"
    }
    assert set(draft["prompt_sha256"]) == {
        "CARDIOLOGY", "NEUROLOGY", "PULMONOLOGY", "GASTROENTEROLOGY", "GENERAL_MEDICINE",
            "planner", "consensus", "critic_answer", "critic_compare",
            "reassessment_CARDIOLOGY", "reassessment_NEUROLOGY", "reassessment_PULMONOLOGY",
            "reassessment_GASTROENTEROLOGY", "reassessment_GENERAL_MEDICINE",
    }
    assert local_patient.LocalPatientPilot.approved_configuration(draft) == (
        PROFILES["evidence-grounded"].model_copy(update={"consensus": "single", "critic": "cove"}), 17
    )
    with pytest.raises(ValueError, match="approval payload"):
        local_patient.LocalPatientPilot.expected_intake(local_patient.CUSTOM_DEMONSTRATION_STAGE)
    assert local_patient.LocalPatientPilot.expected_intake(
        local_patient.CUSTOM_DEMONSTRATION_STAGE, draft
    ) == intake
    raw_draft = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake,
                                       capture_raw_responses=True)
    assert raw_draft["capture_raw_synthetic_responses"] is True
    assert raw_draft["intake_payload"] == draft["intake_payload"]


def test_fully_populated_intake_and_nonsynthetic_inputs(monkeypatch):
    stub_bindings(monkeypatch)
    intake = custom_intake()
    assert all(getattr(intake, field) is not None for field in (
        "age", "gender", "chief_complaint", "symptoms", "duration", "severity", "progression",
        "conditions", "medications", "allergies", "vitals", "investigations", "additional",
        "warning_signs",
    ))
    assert local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake)["intake_payload"] == intake.model_dump(mode="json")
    invalid = PatientIntake.model_construct(**{**intake.model_dump(), "synthetic": False})
    with pytest.raises(ValueError, match="validated synthetic"):
        local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, invalid)


def test_raw_response_capture_requires_matching_source_bound_proposal(monkeypatch, tmp_path):
    stub_bindings(monkeypatch)
    intake = custom_intake()
    draft = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake,
                                   capture_raw_responses=True)
    approval = {**draft, "status": "authorized", "private_local_evidence_approved": True,
                "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()}
    path = tmp_path / "raw-approved.json"
    path.write_text(json.dumps(approval, sort_keys=True), encoding="utf-8")
    path.chmod(0o600)
    pilot = local_patient.LocalPatientPilot(path, sha256(path.read_bytes()).hexdigest())
    assert pilot.validate(intake)["capture_raw_synthetic_responses"] is True

    no_raw_proposal = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake)
    assert no_raw_proposal["capture_raw_synthetic_responses"] is False
    assert no_raw_proposal != draft


def test_custom_proposal_cli_is_proposal_only_and_operator_file_scoped(monkeypatch, tmp_path, capsys):
    stub_bindings(monkeypatch)
    intake = custom_intake()
    path = tmp_path / "fictional-intake.json"
    path.write_text(intake.model_dump_json(), encoding="utf-8")
    path.chmod(0o600)
    monkeypatch.setattr(sys, "argv", ["medagentx-local-patient", "--proposal-intake", str(path)])
    assert local_patient.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "proposal_only"
    assert payload["stage"] == local_patient.CUSTOM_DEMONSTRATION_STAGE
    assert "expires_at" not in payload and "private_local_evidence_approved" not in payload
    assert sorted(item.name for item in tmp_path.iterdir()) == ["fictional-intake.json"]

    linked = tmp_path / "linked-intake.json"
    linked.symlink_to(path)
    monkeypatch.setattr(sys, "argv", ["medagentx-local-patient", "--proposal-intake", str(linked)])
    with pytest.raises(SystemExit) as error:
        local_patient.main()
    assert error.value.code == 2


def test_custom_controlled_runner_projects_valid_report_and_consumes_test_approval(monkeypatch, tmp_path):
    from datetime import datetime, timedelta, timezone
    from uuid import uuid4

    from app.gemini import ModelResponse
    from app.report.demo import _fixture
    from app.report.patient import PatientReport, patient_report
    from app.report.pdf import render_patient_pdf
    from app.report.schemas import ClinicalReport

    stub_bindings(monkeypatch)
    monkeypatch.setattr(local_patient, "evidence_config", lambda: (None, None))
    install = tmp_path / "install"
    install.mkdir(mode=0o700)
    install.chmod(0o700)
    monkeypatch.setattr(local_patient, "INSTALL", install)
    intake = custom_intake()
    draft = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake)
    approval = {**draft, "status": "authorized", "private_local_evidence_approved": True,
                "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()}
    path = tmp_path / "controlled-approval.json"
    path.write_text(json.dumps(approval, sort_keys=True), encoding="utf-8")
    path.chmod(0o600)
    digest = sha256(path.read_bytes()).hexdigest()

    class Worker:
        def __init__(self):
            self.stages = []
            self.cancelled = False

        def __call__(self, request):
            self.stages.append(request.stage)
            if request.stage == "critic_compare":
                payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
                return ModelResponse({"results": [
                    {"c": index, "v": "insufficient", "why": "The controlled evidence is limited.",
                     "act": "qualify", "s": [], "o": [], "x": [], "limits": []}
                    for index, _row in enumerate(payload["comparisons"])
                ]})
            payload = (general_medicine_response(intake) if request.stage == "GeneralMedicine"
                       else _fixture(request, "full", ("GeneralMedicine",)).payload)
            return ModelResponse(payload, usage={"input_tokens": 20, "output_tokens": 10,
                                 "total_tokens": 30}, revision=local_patient.MODEL_REVISION,
                                 finish_reason="STOP")

        def provenance(self):
            return {"mode": "controlled_test", "model_sha256": local_patient.MODEL_SHA,
                    "dispatches": len(self.stages)}

        def cancel(self):
            self.cancelled = True

    class RuntimeContext:
        def __init__(self, controlled_worker):
            self.worker = controlled_worker

        def __enter__(self):
            return self.worker

        def __exit__(self, *_exc):
            self.worker.closed = True

    worker = Worker()
    pilot = local_patient.LocalPatientPilot(
        path, digest, runtime_factory=lambda _limits: RuntimeContext(worker)
    )
    result = pilot.run(intake, uuid4())
    canonical = ClinicalReport.model_validate(result["report"])
    assert canonical.validation_status == "passed"
    assert canonical.reproducibility.model_settings["specialist_response_contract"] == (
            "local-structured-differential-v2"
    )
    assert canonical.reproducibility.model_settings["specialist_differential_statuses"] == {
        "GeneralMedicine": "tentative"
    }
    possibility = "A digestive explanation for the reported after-meal nausea and intermittent abdominal discomfort"
    view = next(canonical.claims[item] for item in canonical.hypothesis_ids
                if canonical.claims[item].original.text == possibility)
    assert view.finding is not None and view.finding.verdict == "insufficient"
    assert canonical.consensus.synthesis is not None
    assert result["metadata"]["mode"] == "local"
    assert result["metadata"]["attempt_count"] == 5
    assert result["metadata"]["refinement"]["status"] == "not_required"
    assert not any(stage.startswith("reassessment_1_") for stage in worker.stages)
    assert worker.stages == ["planner", "GeneralMedicine", "consensus", "critic_answer", "critic_compare"]
    assert canonical.consensus.method == "llm"
    assert canonical.reproducibility.model_settings["consensus_profile"] == D_CUSTOM_SYNTHESIS_PROFILE
    projection = PatientReport.model_validate(patient_report(
        canonical, intake, datetime.now(timezone.utc),
        notice=local_patient.DEMONSTRATION_NOTICE,
    ))
    patient_conditions = projection.sections["Possible medical conditions"]
    assert any(possibility in line for line in patient_conditions), patient_conditions
    assert any("remains uncertain" in line for line in patient_conditions)
    pdf = render_patient_pdf(projection)
    assert pdf.startswith(b"%PDF-") and b"/Type /Page" in pdf
    assert b"startxref" in pdf and pdf.rstrip().endswith(b"%%EOF")
    import shutil
    from subprocess import check_output
    if shutil.which("pdftotext"):
        pdf_text = check_output(["pdftotext", "-", "-"], input=pdf).decode()
        normalized_pdf = " ".join(pdf_text.split())
        assert possibility in normalized_pdf, pdf_text
        assert "not diagnoses" in normalized_pdf.casefold()
    assert (install / f"{digest}.used").is_file()
    assert not pilot.available()
    assert pilot._worker is None and worker.closed


def test_custom_insufficient_information_abstains_without_fabricating_differential(monkeypatch, tmp_path):
    from datetime import datetime, timedelta, timezone
    from uuid import uuid4

    from app.gemini import ModelResponse
    from app.report.demo import _fixture
    from app.report.patient import patient_report
    from app.report.pdf import render_patient_pdf
    from app.report.schemas import ClinicalReport

    stub_bindings(monkeypatch)
    monkeypatch.setattr(local_patient, "evidence_config", lambda: (None, None))
    install = tmp_path / "install"
    install.mkdir(mode=0o700)
    install.chmod(0o700)
    monkeypatch.setattr(local_patient, "INSTALL", install)
    intake = custom_intake(
        chief_complaint="Unspecified discomfort",
        symptoms="Unspecified discomfort; no other symptom details supplied.",
        duration=None, severity=None, progression=None, conditions=None, medications=None,
        allergies=None, vitals=None, investigations=None, additional=None,
    )
    draft = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake)
    approval = {**draft, "status": "authorized", "private_local_evidence_approved": True,
                "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()}
    path = tmp_path / "controlled-insufficient-approval.json"
    path.write_text(json.dumps(approval, sort_keys=True), encoding="utf-8")
    path.chmod(0o600)
    digest = sha256(path.read_bytes()).hexdigest()

    class Worker:
        def __init__(self):
            self.stages = []
            self.closed = False

        def __call__(self, request):
            self.stages.append(request.stage)
            payload = (general_medicine_response(intake, insufficient=True)
                       if request.stage == "GeneralMedicine"
                       else _fixture(request, "full", ("GeneralMedicine",), intake.case_text()).payload)
            return ModelResponse(payload, usage={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
                                 revision=local_patient.MODEL_REVISION, finish_reason="STOP")

        def provenance(self):
            return {"mode": "controlled_test", "model_sha256": local_patient.MODEL_SHA,
                    "dispatches": len(self.stages)}

        def cancel(self):
            pass

    class RuntimeContext:
        def __init__(self, worker):
            self.worker = worker

        def __enter__(self):
            return self.worker

        def __exit__(self, *_exc):
            self.worker.closed = True

    worker = Worker()
    pilot = local_patient.LocalPatientPilot(path, digest,
        runtime_factory=lambda _limits: RuntimeContext(worker))
    result = pilot.run(intake, uuid4())
    canonical = ClinicalReport.model_validate(result["report"])
    assert canonical.validation_status == "passed"
    assert canonical.reproducibility.model_settings["specialist_differential_statuses"] == {
        "GeneralMedicine": "insufficient"
    }
    assert not canonical.hypothesis_ids
    assert not any(view.original.kind == "hypothesis" for view in canonical.claims.values())
    assert not any(item.kind == "hypothesis" for item in canonical.items.values())
    assert canonical.specialists
    assert any("A more specific description" in item.text for item in canonical.items.values())
    projection = patient_report(canonical, intake, datetime.now(timezone.utc))
    assert projection.sections["Possible medical conditions"] == [
        "No validated possible-condition assessment is available."
    ]
    missing = "\n".join(projection.sections["Further investigations and missing information"])
    assert "A more specific description of the symptoms is needed." in missing
    assert "No physical examination or investigation results were supplied." in missing
    assert not any("digestive explanation" in line.casefold()
                   for lines in projection.sections.values() for line in lines)
    pdf = render_patient_pdf(projection)
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    import shutil
    from subprocess import check_output
    if shutil.which("pdftotext"):
        pdf_text = check_output(["pdftotext", "-", "-"], input=pdf).decode()
        assert "No validated possible-condition assessment is available." in pdf_text
        assert "A more specific description of the symptoms is needed." in pdf_text
    assert pilot._worker is None and worker.closed
    assert (install / f"{digest}.used").is_file()


@pytest.mark.parametrize("field,value", [
    ("age", 60), ("gender", "Other"), ("chief_complaint", "Changed complaint."),
    ("symptoms", "Changed symptom."), ("duration", "Changed duration."),
    ("severity", "Changed severity."), ("progression", "Changed progression."),
    ("conditions", "Changed conditions."), ("medications", "Changed medication."),
    ("allergies", "Changed allergy."), ("vitals", "Changed vitals."),
    ("investigations", "Changed result."), ("additional", "Changed additional info."),
    ("warning_signs", True), ("synthetic", False),
])
def test_any_changed_custom_intake_field_is_rejected(monkeypatch, tmp_path, field, value):
    stub_bindings(monkeypatch)
    intake = custom_intake()
    path, digest = write_approval(tmp_path, intake, monkeypatch=monkeypatch)
    pilot = local_patient.LocalPatientPilot(path, digest)
    assert pilot.validate(intake)["stage"] == local_patient.CUSTOM_DEMONSTRATION_STAGE
    changed = intake.model_copy(update={field: value})
    with pytest.raises(ValueError, match="outside|validated synthetic"):
        pilot.validate(changed)


@pytest.mark.parametrize("change", [
    {"policy": "other-policy"},
    {"policy": "medagentx-local-qwen3-custom-demonstration-v1"}, {"profile": "advanced-research"},
    {"workflow_options": {"profile": "advanced-research"}},
    {"source_sha256": "9" * 64},
    {"evidence": {"text_sha256": "9" * 64}}, {"model_sha256": "9" * 64},
    {"model_revision": "other-revision"}, {"runtime_sha256": "9" * 64},
    {"runtime_revision": "other-runtime"}, {"runtime_server_sha256": "9" * 64},
    {"chat_template_sha256": "9" * 64}, {"prompt_sha256": {"planner": "9" * 64}},
    {"schema_sha256": {"planner": "9" * 64}}, {"max_dispatches": 7},
    {"response_contract": "legacy-l1"}, {"response_policy_sha256": "9" * 64},
    {"consensus_profile": "other"}, {"consensus_mode": "adaptive"},
    {"consensus_max_provider_attempts": 2}, {"consensus_output_cap": 1},
    {"model_invocation_ceiling": 7}, {"hypothesis_equivalence_sha256": "9" * 64},
    {"max_attempts_per_stage": 2}, {"context_tokens": 1}, {"threads": 1},
    {"startup_seconds": 1}, {"minimum_available_kib": 1},
    {"request_seconds": 241}, {"workflow_seconds": 901},
])
def test_custom_approval_rejects_binding_and_limit_changes(monkeypatch, tmp_path, change):
    stub_bindings(monkeypatch)
    intake = custom_intake()
    path, digest = write_approval(tmp_path, intake, monkeypatch=monkeypatch, changes=change)
    pilot = local_patient.LocalPatientPilot(path, digest)
    assert not pilot.available()
    with pytest.raises(ValueError):
        pilot.validate(intake)
    assert not (tmp_path / f"{digest}.used").exists()


def test_custom_approval_rejects_expiry_file_change_replay_and_payload_tampering(monkeypatch, tmp_path):
    stub_bindings(monkeypatch)
    monkeypatch.setattr(local_patient, "INSTALL", tmp_path)
    intake = custom_intake()
    expired_path, expired_digest = write_approval(tmp_path, intake, monkeypatch=monkeypatch, expired=True)
    with pytest.raises(ValueError, match="expired"):
        local_patient.LocalPatientPilot(expired_path, expired_digest).validate(intake)

    path, digest = write_approval(tmp_path, intake, monkeypatch=monkeypatch)
    path.write_text(path.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        local_patient.LocalPatientPilot(path, digest).validate(intake)

    path, digest = write_approval(tmp_path, intake, monkeypatch=monkeypatch)
    data = json.loads(path.read_text())
    data["intake_payload"]["age"] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    path.chmod(0o600)
    digest = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="outside|bind"):
        local_patient.LocalPatientPilot(path, digest).validate(intake)

    path, digest = write_approval(tmp_path, intake, monkeypatch=monkeypatch)
    (tmp_path / f"{digest}.used").write_text("already consumed\n")
    pilot = local_patient.LocalPatientPilot(path, digest)
    assert not pilot.available()
    with pytest.raises(ValueError, match="consumed"):
        pilot.configuration()


def test_fixed_demonstrations_and_research_stages_keep_their_policies(monkeypatch):
    stub_bindings(monkeypatch)
    for stage in ("D1", "D2", "D3", "D4"):
        intake = local_patient.LocalPatientPilot.expected_intake(stage)
        draft = local_patient.proposal(stage, intake)
        assert local_patient.is_demonstration_stage(stage)
        assert draft["policy"] == local_patient.DEMONSTRATION_POLICY
        assert "intake_payload" not in draft
        assert draft["max_dispatches"] == 6 and draft["workflow_seconds"] == 900
    assert local_patient.is_demonstration_stage(local_patient.CUSTOM_DEMONSTRATION_STAGE)
    for stage in ("L1", "L1-R", "L2", "L3"):
        assert not local_patient.is_demonstration_stage(stage)
    assert not local_patient.is_demonstration_stage(None)


def test_real_ddxplus_development_intake_can_make_custom_proposal(monkeypatch):
    stub_bindings(monkeypatch)
    path = local_patient.ROOT / ".medagentx/phase1d-ddxplus-v2-subsets/train-model-inputs.jsonl"
    if not path.is_file():
        pytest.skip("Owner-local DDXPlus development subset is unavailable.")
    intake = PatientIntake.model_validate(json.loads(path.read_text().splitlines()[0])["intake"])
    draft = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, intake)
    assert draft["intake_payload"] == intake.model_dump(mode="json")
    assert draft["intake_sha256"] == local_patient.intake_digest(intake)
    assert draft["status"] == "proposal_only"


def test_public_api_does_not_offer_admin_approval_or_proposal_routes():
    from app.api.config import ApiSettings
    from app.api.main import create_app

    app = create_app(ApiSettings())
    paths = app.openapi()["paths"]
    assert not any("approval" in path.casefold() or "proposal" in path.casefold() for path in paths)
    assert "/api/v1/patient-assessments/local" in paths
    assert "post" in paths["/api/v1/patient-assessments/local"]
